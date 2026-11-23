"""Score Kafka transactions through FastAPI and publish acknowledged predictions."""

from argparse import ArgumentParser
from contextlib import closing
from dataclasses import asdict, dataclass
from http.client import HTTPException
import json
from math import isfinite
from pathlib import Path
import sqlite3
import sys
from time import monotonic, perf_counter_ns
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

from confluent_kafka import Consumer, KafkaException, Producer
from pydantic import ValidationError

from .stream_events import PredictionEvent, TransactionEvent, encode_event
from .stream_kafka import (
    CONSUMER_BATCH_SIZE, PREDICTIONS_TOPIC, TRANSACTIONS_TOPIC, commit_offsets, consumer_config, load_config,
)
from .stream_state import open_store, record_rejection


BATCH_WAIT_SECONDS = 0.25
SCORE_TOLERANCE = 1e-12


class RecordRejection(ValueError):
    """Input that cannot be scored and can be acknowledged after durable rejection."""


@dataclass
class ScoringCounts:
    consumed: int = 0
    published: int = 0
    rejected: int = 0
    committed: int = 0


def read_transaction(message):
    try:
        transaction = TransactionEvent.model_validate_json(message.value())
    except ValidationError as exc:
        issue = exc.errors(include_input=False, include_url=False)[0]
        field = ".".join(map(str, issue["loc"])) or "event"
        raise RecordRejection(f"Invalid transaction field {field} ({issue['type']})") from exc
    if message.key() != transaction.event_id.encode("utf-8"):
        raise RecordRejection("Transaction message key does not match event_id")
    return transaction


def request_prediction(path, content, config, opener):
    request = Request(
        f"{config.api_base_url.rstrip('/')}{path}",
        data=json.dumps(content, allow_nan=False).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    started = perf_counter_ns()
    try:
        with opener.open(request, timeout=config.api_timeout) as response:
            payload = json.load(response)
    except HTTPError as exc:
        exc.close()
        if exc.code == 422:
            raise RecordRejection("FastAPI rejected the transaction features (HTTP 422)") from exc
        raise RuntimeError(f"FastAPI prediction failed with HTTP {exc.code}") from exc
    except (HTTPException, OSError, ValueError) as exc:
        raise RuntimeError(f"FastAPI prediction response could not be read: {exc}") from exc
    return payload, (perf_counter_ns() - started) / 1_000_000


def prediction_event(transaction, payload, config, latency_ms):
    if not isinstance(payload, dict):
        raise RuntimeError("FastAPI prediction returned an unexpected response shape")
    score = payload.get("fraud_score")
    decision = payload.get("decision")
    threshold = payload.get("threshold")
    model_version = payload.get("model_version")
    if type(score) not in (float, int) or not 0 <= score <= 1:
        raise RuntimeError("FastAPI prediction returned an invalid fraud score")
    if model_version != config.model_version or type(threshold) not in (float, int) or threshold != config.threshold:
        raise RuntimeError("FastAPI prediction does not match the configured model version and threshold")
    if type(decision) is not int or decision != int(score >= threshold):
        raise RuntimeError("FastAPI prediction returned an inconsistent threshold decision")

    return PredictionEvent(
        **transaction.model_dump(), fraud_score=score, decision=decision, threshold=threshold,
        model_version=model_version, scoring_latency_ms=latency_ms,
    )


def score_transaction(transaction, config, opener):
    payload, latency_ms = request_prediction("/predict", transaction.features, config, opener)
    return prediction_event(transaction, payload, config, latency_ms)


def score_transactions(transactions, config, opener):
    payload, latency_ms = request_prediction(
        "/predict-batch", {"transactions": [item.features for item in transactions]}, config, opener,
    )
    results = payload.get("results") if isinstance(payload, dict) else None
    if not isinstance(results, list) or len(results) != len(transactions):
        raise RuntimeError("FastAPI prediction returned an unexpected batch size")
    # Report the shared HTTP request time per record in a successful batch.
    latency_per_record = latency_ms / len(transactions)
    predictions = []
    for transaction, result in zip(transactions, results, strict=True):
        prediction = prediction_event(transaction, result, config, latency_per_record)
        # Match earlier single-request decisions when floating-point rounding can affect the threshold.
        if abs(prediction.fraud_score - config.threshold) <= SCORE_TOLERANCE:
            prediction = score_transaction(transaction, config, opener)
        predictions.append(prediction)
    return predictions


def publish_predictions(producer, predictions, timeout):
    if not predictions:
        return
    acknowledgments = []

    def delivered(error, message):
        acknowledgments.append(error)

    for prediction in predictions:
        producer.produce(
            PREDICTIONS_TOPIC, key=prediction.event_id.encode("utf-8"),
            value=encode_event(prediction), on_delivery=delivered,
        )
    if producer.flush(timeout) or len(acknowledgments) != len(predictions):
        raise RuntimeError("Kafka prediction delivery did not finish before the timeout")
    for error in acknowledgments:
        if error is not None:
            raise KafkaException(error)


def reject_transaction(database, message, error, counts):
    record_rejection(
        database, consumer_role="scorer", topic=message.topic(),
        partition=message.partition(), offset=message.offset(),
        reason=str(error), payload=message.value(),
    )
    counts.rejected += 1


def score_batch(messages, database, counts, config, opener):
    valid = []
    for message in messages:
        error = message.error()
        if error is not None:
            raise KafkaException(error)
        try:
            valid.append((message, read_transaction(message)))
        except RecordRejection as error:
            reject_transaction(database, message, error, counts)
    if len(valid) > 1:
        try:
            return score_transactions([transaction for _, transaction in valid], config, opener)
        except RecordRejection:
            # Isolate a rejected row and respect servers configured with smaller batch limits.
            pass

    predictions = []
    for message, transaction in valid:
        try:
            predictions.append(score_transaction(transaction, config, opener))
        except RecordRejection as error:
            reject_transaction(database, message, error, counts)
    return predictions


def consume_transactions(config, idle_timeout=None):
    counts = ScoringCounts()
    opener = build_opener(ProxyHandler({}))
    producer = Producer({
        "bootstrap.servers": config.bootstrap_servers,
        "enable.idempotence": True,
        "acks": "all",
    })
    with closing(open_store(config.db_path)) as database:
        consumer = Consumer(consumer_config(config, config.scorer_group))
        try:
            consumer.subscribe([TRANSACTIONS_TOPIC])
            last_activity = monotonic()
            while True:
                messages = consumer.consume(CONSUMER_BATCH_SIZE, timeout=BATCH_WAIT_SECONDS)
                if not messages:
                    if idle_timeout is not None and monotonic() - last_activity >= idle_timeout:
                        break
                    continue
                counts.consumed += len(messages)
                predictions = score_batch(messages, database, counts, config, opener)
                publish_predictions(producer, predictions, config.kafka_timeout)
                counts.published += len(predictions)

                commit_offsets(consumer, messages)
                counts.committed += len(messages)
                last_activity = monotonic()
        except KeyboardInterrupt:
            pass
        finally:
            consumer.close()
    return counts


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="project Stage 4 config path")
    parser.add_argument("--idle-timeout", type=float, help="exit after this many seconds without a transaction")
    args = parser.parse_args()
    if args.idle_timeout is not None and (not isfinite(args.idle_timeout) or args.idle_timeout <= 0):
        parser.error("--idle-timeout must be positive and finite")
    try:
        counts = consume_transactions(load_config(args.config), idle_timeout=args.idle_timeout)
    except (KafkaException, OSError, RuntimeError, ValueError, sqlite3.Error) as exc:
        print(f"Scoring consumer stopped: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({"status": "ok", "consumer": "scorer", **asdict(counts)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
