"""Capture Kafka offsets and reconcile a completed integration replay."""

import argparse
from contextlib import ExitStack, closing
import json
from math import isfinite
from pathlib import Path
from time import monotonic, sleep

from confluent_kafka import Consumer

from fraud_detection.monitoring import project_path, read_json, read_receipt, write_json
from fraud_detection.replay import REPLAY_SCENARIOS
from fraud_detection.stream_kafka import LABELS_TOPIC, PREDICTIONS_TOPIC, TRANSACTIONS_TOPIC, load_config
from scripts.check_stage4 import offset_snapshot
from tests.kafka_integration import query


ROOT = Path(__file__).resolve().parents[1]
FULL_REPLAY_QUERY_TIMEOUT = 120


def open_readers(stack, config, bootstrap_servers):
    groups = (
        (config.scorer_group, [TRANSACTIONS_TOPIC]),
        (config.monitor_group, [LABELS_TOPIC, PREDICTIONS_TOPIC]),
    )
    readers = []
    for group, topics in groups:
        reader = Consumer({
            "bootstrap.servers": bootstrap_servers,
            "group.id": group,
            "enable.auto.commit": False,
        })
        readers.append((stack.enter_context(closing(reader)), topics))
    return readers


def drain(readers, kafka_timeout, drain_timeout):
    deadline = monotonic() + drain_timeout
    while True:
        offsets = offset_snapshot(readers, kafka_timeout)
        if all(row["lag"] == 0 for row in offsets.values()) or monotonic() >= deadline:
            return offsets
        sleep(2)


def reconcile(args, receipt, before, after, release):
    replay_id = receipt["replay_id"]
    produced = receipt["acknowledged"][TRANSACTIONS_TOPIC]
    scenario_rows = query(args, """
        SELECT scenario, COUNT(*) AS records, COUNT(DISTINCT event_id) AS unique_scored,
               COUNT(DISTINCT CASE WHEN class_label IS NOT NULL THEN event_id END) AS labeled,
               MIN(source_offset) AS first_offset, MAX(source_offset) AS last_offset,
               MIN(model_version) AS first_model, MAX(model_version) AS last_model,
               MIN(threshold) AS min_threshold, MAX(threshold) AS max_threshold
        FROM joined_predictions WHERE replay_id = ? GROUP BY scenario
    """, replay_id, timeout=FULL_REPLAY_QUERY_TIMEOUT)
    total = query(args, """
        SELECT COUNT(DISTINCT event_id) AS unique_scored,
               COUNT(DISTINCT CASE WHEN class_label IS NOT NULL THEN event_id END) AS labeled,
               (SELECT COUNT(*) FROM labels WHERE replay_id = ?) AS labels_stored
        FROM joined_predictions WHERE replay_id = ?
    """, replay_id, replay_id, timeout=FULL_REPLAY_QUERY_TIMEOUT)[0]
    total.update(
        produced=produced,
        pending_labels=total["unique_scored"] - total["labeled"],
        pending_predictions=total["labels_stored"] - total["labeled"],
    )
    ranges = [
        (topic, before[topic]["high_watermark"], after[topic]["high_watermark"])
        for topic in after
    ]
    rejections = query(args, """
        WITH replay_ranges(topic, start_offset, end_offset) AS (VALUES (?, ?, ?), (?, ?, ?), (?, ?, ?))
        SELECT topic, consumer_role, reason, COUNT(*) AS records
        FROM rejections JOIN replay_ranges USING (topic)
        WHERE partition = 0 AND "offset" >= start_offset AND "offset" < end_offset
        GROUP BY topic, consumer_role, reason ORDER BY topic, consumer_role, reason
    """, *(field for span in ranges for field in span), timeout=FULL_REPLAY_QUERY_TIMEOUT)
    total["rejected"] = sum(row["records"] for row in rejections)

    by_scenario = {row["scenario"]: row for row in scenario_rows}
    scenarios = {}
    for scenario in REPLAY_SCENARIOS:
        row = by_scenario.get(scenario, {})
        scenarios[scenario] = {
            "produced": receipt["scenario_counts"][scenario],
            "unique_scored": row.get("unique_scored", 0),
            "labeled": row.get("labeled", 0),
            "first_prediction_offset": row.get("first_offset"),
            "last_prediction_offset": row.get("last_offset"),
        }
    ordered_rows = [by_scenario[name] for name in REPLAY_SCENARIOS if name in by_scenario]
    topic_messages = {topic: end - start for topic, start, end in ranges}
    prediction_start = before[PREDICTIONS_TOPIC]["high_watermark"]
    prediction_end = after[PREDICTIONS_TOPIC]["high_watermark"]
    checks = {
        "broker_drained_before_and_after": all(row["lag"] == 0 for offsets in (before, after) for row in offsets.values()),
        "broker_inputs_match_receipt": topic_messages[TRANSACTIONS_TOPIC] == topic_messages[LABELS_TOPIC] == produced,
        "broker_predictions_cover_replay": topic_messages[PREDICTIONS_TOPIC] >= produced,
        "replay_counts_reconcile": total["unique_scored"] == total["labeled"] == total["labels_stored"] == produced,
        "scenario_counts_reconcile": set(by_scenario) == set(REPLAY_SCENARIOS) and all(
            row["records"] == row["unique_scored"] == row["labeled"] == receipt["scenario_counts"][row["scenario"]]
            for row in ordered_rows
        ),
        "scenario_order_preserved": len(ordered_rows) == len(REPLAY_SCENARIOS) and all(
            previous["last_offset"] < next_row["first_offset"] for previous, next_row in zip(ordered_rows, ordered_rows[1:])
        ) and all(prediction_start <= row["first_offset"] <= row["last_offset"] < prediction_end for row in ordered_rows),
        "model_version_and_threshold_match": len(ordered_rows) == len(REPLAY_SCENARIOS) and all(
            row["first_model"] == row["last_model"] == release["model_version"]
            and row["min_threshold"] == row["max_threshold"] == release["threshold"]
            for row in ordered_rows
        ),
        "no_durable_rejections": total["rejected"] == 0,
    }
    return {
        "status": "passed" if all(checks.values()) else "failed",
        "replay_id": replay_id,
        "producer": receipt,
        "release": release,
        "total": total,
        "scenarios": scenarios,
        "kafka": {
            "before": before, "after": after, "messages": topic_messages,
            "additional_prediction_messages": max(0, topic_messages[PREDICTIONS_TOPIC] - produced),
        },
        "rejections": rejections,
        "checks": checks,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap-servers")
    commands = parser.add_subparsers(dest="command", required=True)
    offsets = commands.add_parser("offsets", help="Capture offsets before streaming the replay")
    offsets.add_argument("--output", type=Path)
    summary = commands.add_parser("reconcile", help="Wait for the replay to drain and validate the counts")
    for name in ("receipt", "before", "deployment", "output"):
        summary.add_argument(f"--{name}", required=True, type=Path)
    summary.add_argument("--compose-project", help="Read SQLite inside the Compose monitor container")
    summary.add_argument("--db-path", type=Path, help="Read a local SQLite database when Compose is not used")
    summary.add_argument("--drain-timeout", type=float, default=300.0)
    args = parser.parse_args()
    config = load_config()

    if args.command == "reconcile":
        if not isfinite(args.drain_timeout) or args.drain_timeout <= 0:
            summary.error("--drain-timeout must be positive and finite")
        args.db_path = project_path(ROOT, args.db_path or config.db_path)
        receipt = read_receipt(project_path(ROOT, args.receipt))
        before = read_json(project_path(ROOT, args.before))
        release = read_json(project_path(ROOT, args.deployment))["current"]

    with ExitStack() as stack:
        readers = open_readers(stack, config, args.bootstrap_servers or config.bootstrap_servers)
        if args.command == "offsets":
            report = offset_snapshot(readers, config.kafka_timeout)
        else:
            after = drain(readers, config.kafka_timeout, args.drain_timeout)
            report = reconcile(args, receipt, before, after, release)
    if args.output:
        write_json(project_path(ROOT, args.output), report)
    print(json.dumps(report, indent=2))
    return int(report.get("status") == "failed")


if __name__ == "__main__":
    raise SystemExit(main())
