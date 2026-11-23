"""Verify a short replay, durable joins, rejections, and Kafka consumer recovery."""

import argparse
from contextlib import ExitStack, closing
from datetime import datetime, timezone
import json
from math import isclose
from pathlib import Path
import socket
import subprocess
import sys
from time import monotonic, sleep
from urllib.request import ProxyHandler, Request, build_opener
from uuid import uuid4

from confluent_kafka import Consumer, Producer, TopicPartition

from fraud_detection.replay import load_replay_rows
from fraud_detection.schema import FEATURE_COLUMNS
from fraud_detection.stream_events import LabelEvent, TransactionEvent, encode_event, make_event_id
from fraud_detection.stream_kafka import (
    LABELS_TOPIC, PREDICTIONS_TOPIC, TRANSACTIONS_TOPIC, consumer_config, ensure_topics, load_config,
)
from fraud_detection.stream_state import open_store


ROOT = Path(__file__).resolve().parents[1]
SCORER = "scoring_consumer"
MONITOR = "monitoring_consumer"
ROWS_PER_BATCH = 3


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def wait_for(description, condition, timeout=55):
    until = monotonic() + timeout
    while monotonic() < until:
        result = condition()
        if result:
            return result
        sleep(0.2)
    raise TimeoutError(f"Timed out waiting for {description}")


def stop_worker(process):
    if process.poll() is None:
        process.terminate()
        process.wait(timeout=10)


def start_worker(stack, work, module, phase, config_path, idle=10):
    command = [sys.executable, "-B", "-m", f"fraud_detection.{module}", "--idle-timeout", str(idle)]
    if config_path:
        command.extend(["--config", str(config_path)])
    log = work / f"{phase}-{module}.log"
    with log.open("xb") as stream:
        process = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
    stack.callback(stop_worker, process)
    return process, log


def finish_worker(worker, *, expect_failure=False):
    process, log = worker
    code = process.wait(timeout=60)
    output = log.read_text(encoding="utf-8", errors="replace")
    if expect_failure:
        require(code != 0 and "FastAPI" in output, f"Scorer did not fail on the API outage; see {log}")
        return {"exit_code": code, "message": output.strip().splitlines()[-1]}
    require(code == 0, f"Consumer failed; see {log}: {output[-500:]}")
    lines = output.splitlines()
    for index, line in reversed(list(enumerate(lines))):
        if line.startswith("{"):
            return json.JSONDecoder().raw_decode("\n".join(lines[index:]))[0]
    raise RuntimeError(f"Missing consumer summary in {log}")


def offset_snapshot(readers, timeout):
    snapshot = {}
    for reader, topics in readers:
        partitions = [TopicPartition(topic, 0) for topic in topics]
        for position in reader.committed(partitions, timeout=timeout):
            if position.error is not None:
                raise RuntimeError(f"Could not read the committed offset for {position.topic}: {position.error}")
            low, high = reader.get_watermark_offsets(position, timeout=timeout)
            snapshot[position.topic] = {
                "committed": position.offset,
                "high_watermark": high,
                "lag": high - max(low, position.offset),
            }
    return snapshot


def publish(producer, topic, key, content, timeout):
    deliveries = []
    producer.produce(topic, key=key.encode("utf-8"), value=content, on_delivery=lambda error, record: deliveries.append((error, record)))
    require(producer.flush(timeout) == 0 and len(deliveries) == 1, f"No acknowledgment for {topic}")
    error, record = deliveries[0]
    require(error is None, f"Delivery to {topic} failed: {error}")
    return record.offset()


def make_pair(row, replay_id):
    identity = {"event_id": make_event_id(replay_id, row.synthetic_row_id), "replay_id": replay_id}
    transaction = TransactionEvent(
        **identity, synthetic_row_id=row.synthetic_row_id, emitted_at=datetime.now(timezone.utc).isoformat(),
        scenario=row.scenario, batch_id=row.batch_id, sequence=row.sequence, features=row.features,
    )
    return transaction, LabelEvent(**identity, Class=row.label)


def joined_rows(database, replay_id):
    return database.execute(
        "SELECT * FROM joined_predictions WHERE replay_id = ? ORDER BY source_offset", (replay_id,)
    ).fetchall()


def check_primary_replay(database, replay_id, expected_rows, config, opener):
    rows = joined_rows(database, replay_id)
    require(len(rows) == len(expected_rows), "Stored prediction count differs from the short replay")
    checked_scenarios = set()
    for stored, expected in zip(rows, expected_rows, strict=True):
        require(
            stored["event_id"] == make_event_id(replay_id, expected.synthetic_row_id)
            and (stored["scenario"], stored["batch_id"], stored["sequence"]) == (expected.scenario, expected.batch_id, expected.sequence)
            and stored["class_label"] == expected.label and stored["model_version"] == config.model_version
            and stored["threshold"] == config.threshold and stored["scoring_latency_ms"] > 0,
            "Stored order, label, model identity, or latency differs from the replay contract",
        )
        features = json.loads(stored["features_json"])
        require(tuple(features) == FEATURE_COLUMNS and features == expected.features, "Persisted features differ from the source predictors")
        if expected.scenario not in checked_scenarios:
            request = Request(config.api_base_url + "/predict", data=json.dumps(features).encode("utf-8"), headers={"Content-Type": "application/json"})
            with opener.open(request, timeout=config.api_timeout) as response:
                result = json.load(response)
            require(
                isclose(result["fraud_score"], stored["fraud_score"], abs_tol=1e-12, rel_tol=0)
                and result["decision"] == stored["decision"],
                "Stream result differs from the Stage 3 API",
            )
            checked_scenarios.add(expected.scenario)


def run_check(config_path):
    config = load_config(config_path)
    opener = build_opener(ProxyHandler({}))
    with opener.open(config.api_base_url + "/ready", timeout=config.api_timeout) as response:
        require(json.load(response).get("model_version") == config.model_version, "The Stage 3 API is not serving the selected model")
    broker = ensure_topics(config)
    replay_id = "stage4-smoke-" + uuid4().hex[:12]
    recovery_id = replay_id + "-recovery"
    work = ROOT / ".runtime/stage4" / replay_id
    work.mkdir(parents=True)
    source = list(load_replay_rows(config.bundle_dir, ROWS_PER_BATCH))
    producer = Producer({"bootstrap.servers": config.bootstrap_servers, "enable.idempotence": True, "acks": "all"})

    def send(topic, event):
        return publish(producer, topic, event.event_id, encode_event(event), config.kafka_timeout)

    with ExitStack() as stack:
        database = stack.enter_context(closing(open_store(config.db_path)))
        readers = [
            (stack.enter_context(closing(Consumer(consumer_config(config, config.scorer_group)))), [TRANSACTIONS_TOPIC]),
            (stack.enter_context(closing(Consumer(consumer_config(config, config.monitor_group)))), [LABELS_TOPIC, PREDICTIONS_TOPIC]),
        ]

        def offsets():
            return offset_snapshot(readers, config.kafka_timeout)

        def drain():
            snapshot = offsets()
            return snapshot if all(item["lag"] == 0 for item in snapshot.values()) else None

        def workers(phase):
            return [start_worker(stack, work, module, phase, config_path) for module in (SCORER, MONITOR)]

        initial_workers = workers("replay")
        command = [sys.executable, "-B", "-m", "fraud_detection.replay", "--rows-per-batch", str(ROWS_PER_BATCH), "--replay-id", replay_id]
        if config_path:
            command.extend(["--config", str(config_path)])
        replay = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=120, check=True)
        (work / "replay.json").write_text(replay.stdout, encoding="utf-8")
        replay_summary = json.loads(replay.stdout)
        expected_deliveries = {topic: len(source) for topic in (TRANSACTIONS_TOPIC, LABELS_TOPIC)}
        require(replay_summary["acknowledged"] == expected_deliveries, "Producer acknowledgment counts differ from the replay")

        def primary_joined():
            rows = joined_rows(database, replay_id)
            return len(rows) == len(source) and all(row["class_label"] is not None for row in rows)

        wait_for("all primary replay labels to join", primary_joined)
        primary_offsets = wait_for("primary offsets to drain", drain)
        check_primary_replay(database, replay_id, source, config, opener)
        initial_summaries = [finish_worker(worker) for worker in initial_workers]
        print(f"Primary replay joined {len(source)} predictions across all seven scenario batches.", flush=True)

        # Queue one valid event while the healthy scorer is down. An offline API must leave it pending.
        late_transaction, late_label = make_pair(source[0], recovery_id)
        early_transaction, early_label = make_pair(source[1], recovery_id)
        send(TRANSACTIONS_TOPIC, late_transaction)
        with socket.socket() as unused:
            unused.bind(("127.0.0.1", 0))
            offline_url = f"http://127.0.0.1:{unused.getsockname()[1]}"
        config_source = config_path or ROOT / "configs/stage4.toml"
        config_text = config_source.read_text(encoding="utf-8")
        offline_config = work / "offline-api.toml"
        require(config.api_base_url in config_text, "Could not configure the isolated outage check")
        offline_config.write_text(config_text.replace(config.api_base_url, offline_url, 1), encoding="utf-8")
        failed = start_worker(stack, work, SCORER, "offline", offline_config)
        failure = finish_worker(failed, expect_failure=True)
        after_failure = offsets()
        require(after_failure[TRANSACTIONS_TOPIC]["committed"] == primary_offsets[TRANSACTIONS_TOPIC]["committed"], "API failure committed the pending transaction")
        require(after_failure[PREDICTIONS_TOPIC] == primary_offsets[PREDICTIONS_TOPIC], "API failure emitted a prediction")
        require(after_failure[TRANSACTIONS_TOPIC]["lag"] == 1, "The failed transaction is not pending at the broker")

        restarted_workers = workers("recovery")
        wait_for("prediction with a pending label", lambda: any(row["class_label"] is None for row in joined_rows(database, recovery_id)))
        send(LABELS_TOPIC, late_label)
        wait_for("prediction-first join", lambda: any(row["class_label"] == late_label.Class for row in joined_rows(database, recovery_id)))

        send(LABELS_TOPIC, early_label)
        wait_for("label-first storage", lambda: database.execute(
            "SELECT 1 FROM labels WHERE replay_id = ? AND event_id = ?", (recovery_id, early_label.event_id)
        ).fetchone())
        require(len(joined_rows(database, recovery_id)) == 1, "The label-first fixture unexpectedly had a prediction")
        send(TRANSACTIONS_TOPIC, early_transaction)
        wait_for("label-first join", lambda: len(joined_rows(database, recovery_id)) == 2)

        send(TRANSACTIONS_TOPIC, late_transaction)
        send(LABELS_TOPIC, late_label)
        invalid_transaction = late_transaction.model_dump()
        invalid_transaction["Class"] = late_label.Class
        invalid_label = early_label.model_dump()
        invalid_label["Class"] = 2
        invalid_records = [(TRANSACTIONS_TOPIC, late_transaction.event_id, invalid_transaction, "scorer"),
                           (LABELS_TOPIC, early_label.event_id, invalid_label, "monitor")]
        rejected = []
        for topic, key, payload, role in invalid_records:
            position = publish(producer, topic, key, json.dumps(payload).encode("utf-8"), config.kafka_timeout)
            rejected.append({"consumer_role": role, "topic": topic, "partition": 0, "offset": position})
        final_offsets = wait_for("recovery offsets to drain", drain)
        recovery_summaries = [finish_worker(worker) for worker in restarted_workers]
        require(len(joined_rows(database, recovery_id)) == 2 and all(row["class_label"] is not None for row in joined_rows(database, recovery_id)), "Duplicates inflated recovery counts or lost labels")
        require(final_offsets[PREDICTIONS_TOPIC]["high_watermark"] - primary_offsets[PREDICTIONS_TOPIC]["high_watermark"] == 3, "Expected two recoveries and one duplicate prediction delivery")
        require(recovery_summaries[1]["predictions_duplicate"] == 1 and recovery_summaries[1]["labels_duplicate"] == 1, "Expected both duplicate deliveries to be observed by the monitor")
        for record in rejected:
            result = database.execute(
                'SELECT reason FROM rejections WHERE consumer_role = ? AND topic = ? AND partition = ? AND "offset" = ?',
                tuple(record.values()),
            ).fetchone()
            require(result is not None, "A rejected Kafka record was not recorded durably")
            record["reason"] = result["reason"]
        print("The API outage left one message uncommitted. Restart recovered both label orders without duplicate counts.", flush=True)

        quiet_summaries = [finish_worker(worker) for worker in workers("idle-restart")]
        require(all(summary["committed"] == 0 for summary in quiet_summaries), "Idle restart reprocessed committed records")
        require(offsets() == final_offsets, "Idle restart changed persisted offsets")
        require(primary_joined(), "Primary durable records changed after restart")

    return {
        "status": "passed", "verified_at": datetime.now(timezone.utc).isoformat(), "model_version": config.model_version,
        "threshold": config.threshold, "broker": broker, "database": config.db_path.relative_to(ROOT).as_posix(),
        "replay": {"id": replay_id, "producer": replay_summary, "predictions": len(source), "joined_labels": len(source),
                   "pending_joins": 0, "scenario_batch_order": list(dict.fromkeys((row.scenario, row.batch_id) for row in source))},
        "recovery": {"id": recovery_id, "predictions": 2, "joined_labels": 2, "both_label_arrival_orders": True,
                     "api_failure": failure, "offsets_during_failure": after_failure, "rejections": rejected},
        "consumers": {"replay": initial_summaries, "recovery": recovery_summaries, "idle_restart": quiet_summaries},
        "offsets_after_replay": primary_offsets, "final_offsets": final_offsets,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    report = run_check(args.config)
    path = ROOT / "reports/stage4/integration.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    output = json.dumps(report, indent=2, allow_nan=False) + "\n"
    path.write_text(output, encoding="utf-8")
    print(output, end="")


if __name__ == "__main__":
    main()
