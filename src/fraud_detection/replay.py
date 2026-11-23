"""Replay the existing synthetic scenarios to the transaction and label topics."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import json
from math import isfinite
from pathlib import Path
import sys
from time import monotonic, sleep
from uuid import uuid4

from confluent_kafka import KafkaException, Producer
import numpy as np
import pandas as pd
from pydantic import TypeAdapter

from .data import file_sha256
from .schema import FEATURE_COLUMNS, LABELED_COLUMNS, LABEL_COLUMN, read_labeled_csv
from .stream_events import Identifier, LabelEvent, TransactionEvent, encode_event, make_event_id
from .stream_kafka import LABELS_TOPIC, TRANSACTIONS_TOPIC, StreamConfig, ensure_topics, load_config


REPLAY_SCENARIOS = ("baseline", "strong_feature_drift", "gradual_drift")
METADATA_COLUMNS = [
    "synthetic_row_id", "master_row_index", "scenario", "batch_id", "source_row_id",
    "source_partition", "is_synthetic",
]
REPLAY_ID = TypeAdapter(Identifier)


@dataclass(frozen=True)
class ReplayRow:
    synthetic_row_id: str
    scenario: str
    batch_id: int
    sequence: int
    features: dict[str, float]
    label: int


def _verified_file(bundle_dir: Path, manifest: dict, name: str) -> Path:
    path = bundle_dir / name
    if file_sha256(path) != manifest["artifacts"][name]["sha256"]:
        raise ValueError(f"Replay input digest differs from bundle manifest: {name}")
    return path


def _metadata_by_scenario(bundle_dir: Path, manifest: dict) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    metadata = pd.read_csv(_verified_file(bundle_dir, manifest, "synthetic_metadata.csv"), usecols=METADATA_COLUMNS)
    partitions = pd.read_csv(
        _verified_file(bundle_dir, manifest, "source_partitions.csv"),
        usecols=["source_row_id", "partition", "class_label"],
    ).set_index("source_row_id", verify_integrity=True)
    sequence = np.arange(manifest["synthetic_rows"])
    if (
        not np.array_equal(metadata["master_row_index"], sequence)
        or not metadata["synthetic_row_id"].eq(metadata["master_row_index"].map(lambda index: f"syn_{index + 1:08d}")).all()
        or not metadata["source_partition"].eq("generation").all()
        or not metadata["is_synthetic"].eq(1).all()
    ):
        raise ValueError("Synthetic metadata does not preserve bundle identity or generation provenance")

    blocks = {}
    start = 0
    for settings in manifest["scenario_settings"]:
        name = settings["name"]
        stop = start + settings["rows"]
        block = metadata.iloc[start:stop]
        if name in blocks or len(block) != settings["rows"] or not block["scenario"].eq(name).all():
            raise ValueError(f"Synthetic metadata is not aligned with the manifest block for {name}")
        batches = block["batch_id"]
        if not batches.is_monotonic_increasing or list(batches.unique()) != list(range(1, batches.nunique() + 1)):
            raise ValueError(f"Synthetic batch order is invalid for {name}")
        blocks[name] = block.reset_index(drop=True)
        start = stop
    if start != len(metadata):
        raise ValueError("Manifest scenario blocks do not cover synthetic metadata")
    return blocks, partitions


def load_replay_rows(bundle_dir: Path, rows_per_batch: int | None = None) -> list[ReplayRow]:
    """Verify replay inputs, then select records in source metadata order."""
    if rows_per_batch is not None and rows_per_batch < 1:
        raise ValueError("rows_per_batch must be positive")
    manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    if (
        tuple(manifest["columns"]) != LABELED_COLUMNS
        or tuple(manifest["predictors"]) != FEATURE_COLUMNS
        or manifest["target"] != LABEL_COLUMN
    ):
        raise ValueError("Replay bundle schema differs from the feature contract")
    blocks, partitions = _metadata_by_scenario(bundle_dir, manifest)
    rows = []
    for scenario in REPLAY_SCENARIOS:
        name = f"scenarios/{scenario}.csv"
        frame = read_labeled_csv(_verified_file(bundle_dir, manifest, name))
        block = blocks[scenario]
        if len(frame) != len(block):
            raise ValueError(f"Replay data and metadata row counts differ for {scenario}")
        parents = partitions.reindex(block["source_row_id"])
        if not parents["partition"].eq("generation").all() or not np.array_equal(parents["class_label"], frame[LABEL_COLUMN]):
            raise ValueError(f"Synthetic parent provenance or labels differ for {scenario}")

        if rows_per_batch is not None:
            selected = block.groupby("batch_id", sort=False).cumcount().lt(rows_per_batch)
            frame = frame.loc[selected]
            block = block.loc[selected]
        identifiers = block.loc[:, ["synthetic_row_id", "batch_id", "master_row_index"]].itertuples(index=False, name=None)
        features = frame.loc[:, list(FEATURE_COLUMNS)].itertuples(index=False, name=None)
        for (row_id, batch, sequence), values, label in zip(identifiers, features, frame[LABEL_COLUMN], strict=True):
            predictors = dict(zip(FEATURE_COLUMNS, values, strict=True))
            rows.append(ReplayRow(row_id, scenario, int(batch), int(sequence), predictors, int(label)))
    return rows


def publish_replay(
    config: StreamConfig,
    rows: list[ReplayRow],
    replay_id: str,
    rate: float | None = None,
    *,
    label_first: bool = False,
) -> dict:
    """Publish both event streams and report the acknowledgments of this attempt."""
    replay_id = REPLAY_ID.validate_python(replay_id, strict=True)
    rate = config.rate if rate is None else rate
    if not isfinite(rate) or rate <= 0:
        raise ValueError("Replay rate must be positive and finite")
    if not rows:
        raise ValueError("The replay must contain at least one transaction")

    producer = Producer({
        "bootstrap.servers": config.bootstrap_servers,
        "client.id": "fraud-replay",
        "enable.idempotence": True,
        "acks": "all",
        "allow.auto.create.topics": False,
        "message.timeout.ms": max(1000, int(config.kafka_timeout * 1000)),
    })
    submitted = Counter({TRANSACTIONS_TOPIC: 0, LABELS_TOPIC: 0})
    acknowledged = submitted.copy()
    scenario_counts = Counter()
    failures = Counter()
    first_error = None

    def delivered(error, message):
        nonlocal first_error
        topic = message.topic()
        if error is None:
            acknowledged[topic] += 1
        else:
            failures[topic] += 1
            if first_error is None:
                first_error = str(error)

    start = monotonic()
    next_row_at = start
    for row in rows:
        if first_error is not None:
            break
        delay = next_row_at - monotonic()
        if delay > 0:
            sleep(delay)
        next_row_at = monotonic() + 1 / rate
        event_id = make_event_id(replay_id, row.synthetic_row_id)
        key = event_id.encode("utf-8")
        transaction = TransactionEvent(
            event_id=event_id, replay_id=replay_id, synthetic_row_id=row.synthetic_row_id,
            emitted_at=datetime.now(timezone.utc).isoformat(), scenario=row.scenario,
            batch_id=row.batch_id, sequence=row.sequence, features=row.features,
        )
        label = LabelEvent(event_id=event_id, replay_id=replay_id, Class=row.label)
        events = [(TRANSACTIONS_TOPIC, transaction), (LABELS_TOPIC, label)]
        if label_first:
            events.reverse()
        try:
            for topic, event in events:
                deadline = monotonic() + config.kafka_timeout
                payload = encode_event(event)
                while True:
                    try:
                        producer.produce(topic, value=payload, key=key, on_delivery=delivered)
                        submitted[topic] += 1
                        break
                    except BufferError as exc:
                        if monotonic() >= deadline:
                            raise TimeoutError("Kafka producer queue remained full") from exc
                        producer.poll(0.05)
            scenario_counts[row.scenario] += 1
        except (KafkaException, TimeoutError) as exc:
            if first_error is None:
                first_error = str(exc)
        producer.poll(0)

    remaining = producer.flush(config.kafka_timeout)
    elapsed = monotonic() - start
    complete = first_error is None and remaining == 0 and all(count == len(rows) for count in acknowledged.values())
    return {
        "status": "passed" if complete else "failed",
        "replay_id": replay_id,
        "rate": rate,
        "label_first": label_first,
        "planned_rows": len(rows),
        "submitted_rows": sum(scenario_counts.values()),
        "scenario_counts": dict(scenario_counts),
        "submitted": dict(submitted),
        "acknowledged": dict(acknowledged),
        "delivery_failures": dict(failures),
        "pending_deliveries": remaining,
        "first_delivery_error": first_error,
        "elapsed_seconds": elapsed,
    }


def main() -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--bootstrap-servers")
    parser.add_argument("--rate", type=float, help="maximum submitted transactions per second")
    parser.add_argument("--rows-per-batch", type=int, help="short replay cap on each original metadata batch")
    parser.add_argument("--replay-id", help="reuse the ID explicitly to retry a prior replay")
    parser.add_argument("--label-first", action="store_true", help="enqueue each label before its transaction")
    args = parser.parse_args()
    try:
        config = load_config(args.config)
        if args.bootstrap_servers:
            config = replace(config, bootstrap_servers=args.bootstrap_servers)
        replay_id = REPLAY_ID.validate_python(uuid4().hex if args.replay_id is None else args.replay_id, strict=True)
        if args.rate is not None and (not isfinite(args.rate) or args.rate <= 0):
            raise ValueError("Replay rate must be positive and finite")
        rows = load_replay_rows(config.bundle_dir, args.rows_per_batch)
        ensure_topics(config)
        report = publish_replay(config, rows, replay_id, args.rate, label_first=args.label_first)
    except (KafkaException, OSError, RuntimeError, ValueError, KeyError) as exc:
        print(f"Replay failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
