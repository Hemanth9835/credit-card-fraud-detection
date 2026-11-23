"""Consume Kafka predictions and independent labels into the durable stream store."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import closing
import json
from math import isfinite
from pathlib import Path
import signal
import sqlite3
import sys
from threading import Event
from time import monotonic

from confluent_kafka import Consumer, KafkaException, Message
from pydantic import ValidationError

from .stream_events import LabelEvent, PredictionEvent
from .stream_kafka import CONSUMER_BATCH_SIZE, LABELS_TOPIC, PREDICTIONS_TOPIC, commit_offsets, consumer_config, load_config
from .stream_state import EventConflict, open_store, record_label, record_prediction, record_rejection


def store_message(db: sqlite3.Connection, message: Message, *, commit: bool = True) -> str:
    """Store one broker message or its rejection and report the outcome."""
    topic = message.topic()
    payload = message.value()
    position = {"topic": topic, "partition": message.partition(), "offset": message.offset()}
    try:
        if topic == PREDICTIONS_TOPIC:
            event = PredictionEvent.model_validate_json(payload)
            if message.key() != event.event_id.encode("utf-8"):
                raise EventConflict("Kafka key differs from the prediction event_id")
            return "predictions_" + record_prediction(db, event, **position, commit=commit)
        if topic == LABELS_TOPIC:
            event = LabelEvent.model_validate_json(payload)
            if message.key() != event.event_id.encode("utf-8"):
                raise EventConflict("Kafka key differs from the label event_id")
            return "labels_" + record_label(db, event, **position, commit=commit)
    except ValidationError as exc:
        error = exc.errors(include_url=False, include_context=False, include_input=False)[0]
        field = ".".join(str(part) for part in error["loc"]) or "event"
        reason = f"{field}: {error['msg']}"
    except EventConflict as exc:
        reason = str(exc)
    else:
        raise RuntimeError(f"Monitoring consumer received an unexpected topic {topic!r}")

    record_rejection(db, consumer_role="monitor", reason=reason, payload=payload, **position, commit=commit)
    return "rejected"


def store_batch(db: sqlite3.Connection, messages: list[Message]) -> Counter[str]:
    outcomes = Counter()
    with db:
        for message in messages:
            if message.error() is not None:
                raise KafkaException(message.error())
            outcomes[store_message(db, message, commit=False)] += 1
    return outcomes


def run_monitor(config, *, idle_timeout: float | None = None, stopping: Event | None = None) -> dict[str, int]:
    stats = Counter({
        "predictions_inserted": 0,
        "predictions_duplicate": 0,
        "labels_inserted": 0,
        "labels_duplicate": 0,
        "rejected": 0,
        "committed": 0,
    })
    stopping = Event() if stopping is None else stopping
    with closing(open_store(config.db_path)) as db:
        consumer = Consumer(consumer_config(config, config.monitor_group))
        try:
            consumer.subscribe([PREDICTIONS_TOPIC, LABELS_TOPIC])
            last_activity = monotonic()
            while not stopping.is_set() and (idle_timeout is None or monotonic() - last_activity < idle_timeout):
                messages = consumer.consume(CONSUMER_BATCH_SIZE, timeout=0.25)
                if not messages:
                    continue
                outcomes = store_batch(db, messages)
                commit_offsets(consumer, messages)
                stats.update(outcomes)
                stats["committed"] += len(messages)
                last_activity = monotonic()
        except KeyboardInterrupt:
            pass
        finally:
            consumer.close()
    return dict(stats)


def main() -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--idle-timeout", type=float, help="Exit after this many seconds without a message")
    args = parser.parse_args()
    if args.idle_timeout is not None and (not isfinite(args.idle_timeout) or args.idle_timeout <= 0):
        parser.error("--idle-timeout must be a finite, positive number")
    stopping = Event()
    signal.signal(signal.SIGTERM, lambda *_: stopping.set())
    try:
        summary = run_monitor(load_config(args.config), idle_timeout=args.idle_timeout, stopping=stopping)
    except (KafkaException, OSError, RuntimeError, ValueError, sqlite3.Error) as exc:
        print(f"Monitoring consumer stopped: {exc}", file=sys.stderr, flush=True)
        return 1
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
