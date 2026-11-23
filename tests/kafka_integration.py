"""Exercise the local Kafka scorer and monitor with two synthetic transactions."""

import argparse
from contextlib import ExitStack, closing
from datetime import datetime, timezone
import json
from math import isclose
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from urllib.request import ProxyHandler, Request, build_opener
from uuid import uuid4

from confluent_kafka import Consumer, Producer
import pandas as pd

from fraud_detection.monitoring_metrics import evaluate_window
from fraud_detection.schema import FEATURE_COLUMNS
from fraud_detection.stream_events import LabelEvent, TransactionEvent, encode_event, make_event_id
from fraud_detection.stream_kafka import LABELS_TOPIC, PREDICTIONS_TOPIC, TRANSACTIONS_TOPIC
from scripts.check_stage4 import offset_snapshot, publish, require, wait_for


def query(args, sql, *parameters, timeout=20):
    if args.compose_project:
        # Read WAL state from the same OS as the writer on Docker Desktop.
        command = (
            "import json, sqlite3, sys; "
            "db=sqlite3.connect('file:/app/.runtime/streaming/events.db?mode=ro',uri=True); "
            "db.row_factory=sqlite3.Row; "
            "print(json.dumps([dict(row) for row in db.execute(sys.argv[1],json.loads(sys.argv[2]))]))"
        )
        return json.loads(subprocess.check_output([
            "docker", "compose", "-p", args.compose_project, "exec", "-T", "monitor", "python", "-c", command,
            sql, json.dumps(parameters),
        ], text=True, timeout=timeout))
    with closing(sqlite3.connect(args.db_path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        return [dict(row) for row in db.execute(sql, parameters)]


def fixture(replay_id, sequence, amount, label):
    scenario = "baseline" if sequence == 0 else "strong_feature_drift"
    row = f"fixture-{sequence}"
    event_id = make_event_id(replay_id, row)
    features = dict.fromkeys(FEATURE_COLUMNS, 0.0)
    features["Amount"] = amount
    transaction = TransactionEvent(
        event_id=event_id, replay_id=replay_id, synthetic_row_id=row, scenario=scenario,
        batch_id=1, sequence=sequence, emitted_at=datetime.now(timezone.utc).isoformat(), features=features,
    )
    return transaction, LabelEvent(event_id=event_id, replay_id=replay_id, Class=label)


def smoke(args):
    opener = build_opener(ProxyHandler({}))

    def api(path, body=None):
        request = Request(args.api_url.rstrip("/") + path, data=body, headers={"Content-Type": "application/json"})
        with opener.open(request, timeout=10) as response:
            return json.load(response)

    model = api("/model-info")
    require(api("/ready")["model_version"] == model["model_version"], "API model identity is inconsistent")
    if not args.compose_project:
        wait_for("stream store creation", args.db_path.is_file)

    replay_id = f"ci-{uuid4().hex[:16]}"
    pairs = [fixture(replay_id, 0, 20.0, 0)]
    if not args.quick:
        pairs.append(fixture(replay_id, 1, 120.0, 1))
    producer = Producer({"bootstrap.servers": args.bootstrap_servers, "acks": "all", "enable.idempotence": True})

    def send(topic, event):
        return publish(producer, topic, event.event_id, encode_event(event), 15) + 1

    with ExitStack() as stack:
        readers = []
        for group, topics in ((args.scorer_group, [TRANSACTIONS_TOPIC]), (args.monitor_group, [LABELS_TOPIC, PREDICTIONS_TOPIC])):
            consumer = Consumer({"bootstrap.servers": args.bootstrap_servers, "group.id": group, "enable.auto.commit": False})
            readers.append((stack.enter_context(closing(consumer)), topics))

        def joined():
            return query(args, "SELECT * FROM joined_predictions WHERE replay_id=? ORDER BY sequence", replay_id)

        def drained(minimum=None):
            offsets = offset_snapshot(readers, 10)
            if any(row["lag"] or row["committed"] < (minimum or {}).get(topic, 0) for topic, row in offsets.items()):
                return None
            return offsets

        early, early_label = pairs[0]
        label_offset = send(LABELS_TOPIC, early_label)
        wait_for("the early label to persist", lambda: query(args, "SELECT 1 FROM labels WHERE replay_id=?", replay_id))
        require(not joined(), "The early label produced a prediction before its transaction")
        transaction_offset = send(TRANSACTIONS_TOPIC, early)

        if not args.quick:
            late, late_label = pairs[-1]
            transaction_offset = send(TRANSACTIONS_TOPIC, late)
            wait_for("the prediction before its late label", lambda: any(row["event_id"] == late.event_id and row["class_label"] is None for row in joined()))
            label_offset = send(LABELS_TOPIC, late_label)

        wait_for("joined predictions and labels", lambda: len(joined()) == len(pairs) and all(row["class_label"] is not None for row in joined()))
        minimum = {TRANSACTIONS_TOPIC: transaction_offset, LABELS_TOPIC: label_offset}
        before = wait_for("committed Kafka offsets", lambda: drained(minimum))
        if args.compose_project and not args.quick:
            subprocess.run(["docker", "compose", "-p", args.compose_project, "restart", "scorer", "monitor"], check=True, timeout=60, stdout=sys.stderr)
            require(drained(minimum) == before, "Consumer offsets changed across restart")

        if not args.quick:
            minimum[TRANSACTIONS_TOPIC] = send(TRANSACTIONS_TOPIC, early)
            minimum[LABELS_TOPIC] = send(LABELS_TOPIC, early_label)
            minimum[PREDICTIONS_TOPIC] = before[PREDICTIONS_TOPIC]["high_watermark"] + 1
        offsets = wait_for("the final broker offsets", lambda: drained(minimum))
        rows = joined()
        require(len(rows) == len(pairs), "Duplicate deliveries produced extra persisted predictions")
        label_count = query(args, "SELECT COUNT(*) AS total FROM labels WHERE replay_id=?", replay_id)[0]["total"]
        require(label_count == len(pairs), "Duplicate deliveries produced extra persisted labels")

        for row, (transaction, label) in zip(rows, pairs, strict=True):
            predictors = json.loads(row["features_json"])
            require(tuple(predictors) == FEATURE_COLUMNS and predictors == transaction.features, "Persisted features differ from the input")
            predicted = api("/predict", json.dumps(predictors).encode("utf-8"))
            require(row["event_id"] == transaction.event_id and row["class_label"] == label.Class, "Wrong label join")
            require(row["model_version"] == model["model_version"] == predicted["model_version"], "Wrong release scored the fixture")
            require(row["threshold"] == model["threshold"] and row["decision"] == predicted["decision"], "Kafka and API decisions differ")
            require(isclose(row["fraud_score"], predicted["fraud_score"], abs_tol=1e-12, rel_tol=0), "Kafka and API scores differ")

    checks = {"status": "passed", "replay_id": replay_id, "model_version": model["model_version"], "joined": len(rows), "consumer_lag": {topic: value["lag"] for topic, value in offsets.items()}}
    if not args.quick:
        reference = pd.DataFrame([early.features], columns=FEATURE_COLUMNS)
        drift = {}
        for row in rows:
            frame = pd.DataFrame([{**json.loads(row["features_json"]), "fraud_score": row["fraud_score"], "decision": row["decision"], "class_label": row["class_label"]}])
            result = evaluate_window(frame, reference, [rows[0]["fraud_score"]], model["threshold"], drift_threshold=0.05, min_frauds=1)
            drift[row["scenario"]] = result["drift_alert"]
        require(drift == {"baseline": False, "strong_feature_drift": True}, "Expected a drift alert only for the shifted fixture")
        checks.update(label_arrival_orders=2, duplicates_ignored=True, consumer_restart=bool(args.compose_project), drift_alerts=drift)
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-url", default=os.environ.get("API_URL", "http://127.0.0.1:8000"))
    parser.add_argument("--bootstrap-servers", default=os.environ.get("KAFKA_BOOTSTRAP", "127.0.0.1:9092"))
    parser.add_argument("--db-path", type=Path, default=os.environ.get("STREAM_DB", ".runtime/streaming/events.db"))
    parser.add_argument("--scorer-group", default="fraud-stage4-scorer-v1")
    parser.add_argument("--monitor-group", default="fraud-stage4-monitor-v1")
    parser.add_argument("--compose-project", help="Read SQLite in the monitor container and restart both consumers in the full test")
    parser.add_argument("--quick", action="store_true", help="Run one joined transaction for a deployment health check")
    args = parser.parse_args()
    print(json.dumps(smoke(args), indent=2))


if __name__ == "__main__":
    main()
