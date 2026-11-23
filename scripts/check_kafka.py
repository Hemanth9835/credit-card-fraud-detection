"""Verify a single Kafka broker, a smoke topic, and an acknowledged round trip."""

from argparse import ArgumentParser
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
from time import monotonic
import tomllib
from uuid import uuid4

from confluent_kafka import Consumer, KafkaError, KafkaException, Producer, TopicPartition, libversion
from confluent_kafka.admin import AdminClient, NewTopic


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TOPIC = "stage1-foundation-smoke"


def check_broker(bootstrap_servers, timeout):
    admin = AdminClient({"bootstrap.servers": bootstrap_servers})
    metadata = admin.list_topics(timeout=timeout)
    if len(metadata.brokers) != 1:
        raise RuntimeError(f"Expected one Kafka broker, found {len(metadata.brokers)}")
    created = False
    if TOPIC not in metadata.topics:
        try:
            creation = admin.create_topics(
                [NewTopic(TOPIC, 1, 1)], operation_timeout=timeout, request_timeout=timeout
            )
            creation[TOPIC].result(timeout=timeout)
            created = True
        except KafkaException as exc:
            if exc.args[0].code() != KafkaError.TOPIC_ALREADY_EXISTS:
                raise
    metadata = admin.list_topics(TOPIC, timeout=timeout)
    topic = metadata.topics[TOPIC]
    if topic.error is not None or set(topic.partitions) != {0} or len(topic.partitions[0].replicas) != 1:
        raise RuntimeError(f"Unexpected topic metadata for {TOPIC}")
    return metadata, created


def round_trip(bootstrap_servers, timeout):
    message_id = uuid4().hex
    key = message_id.encode("ascii")
    value = json.dumps({"kind": "foundation-smoke", "message_id": message_id}).encode("utf-8")
    producer = Producer({"bootstrap.servers": bootstrap_servers, "acks": "all", "enable.idempotence": True})
    delivery = []
    producer.produce(
        TOPIC, key=key, value=value, partition=0,
        on_delivery=lambda error, message: delivery.append((error, message)),
    )
    if producer.flush(timeout) or not delivery:
        raise TimeoutError("Kafka producer did not receive an acknowledgment")
    error, sent = delivery[0]
    if error:
        raise KafkaException(error)

    consumer = Consumer({
        "bootstrap.servers": bootstrap_servers,
        "group.id": f"foundation-smoke-{message_id}",
        "enable.auto.commit": False,
        "auto.offset.reset": "error",
    })
    try:
        consumer.assign([TopicPartition(TOPIC, sent.partition(), sent.offset())])
        deadline = monotonic() + timeout
        while (remaining := deadline - monotonic()) > 0:
            received = consumer.poll(remaining)
            if received is None:
                continue
            if received.error() is not None:
                raise KafkaException(received.error())
            if (received.topic(), received.partition(), received.offset(), received.key(), received.value()) != (
                TOPIC, sent.partition(), sent.offset(), key, value
            ):
                raise RuntimeError("Received a record different from the acknowledged Kafka record")
            return message_id, received.offset()
        raise TimeoutError("Kafka consumer did not receive the acknowledged record")
    finally:
        consumer.close()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--timeout", type=float, default=20)
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("timeout must be positive")

    config = tomllib.loads((PROJECT_ROOT / "configs/foundation.toml").read_text(encoding="utf-8"))["kafka"]
    bootstrap_servers = config["bootstrap_servers"]
    report_path = (PROJECT_ROOT / config["report_path"]).resolve()
    if PROJECT_ROOT not in report_path.parents:
        parser.error("report path must be inside the project")
    metadata, topic_created = check_broker(bootstrap_servers, args.timeout)
    message_id, offset = round_trip(bootstrap_servers, args.timeout)

    broker = next(iter(metadata.brokers.values()))
    report = {
        "status": "passed",
        "verified_at": datetime.now(timezone.utc).isoformat(),
        "bootstrap_servers": bootstrap_servers,
        "broker_count": len(metadata.brokers),
        "broker_id": broker.id,
        "cluster_id": metadata.cluster_id,
        "python_client": version("confluent-kafka"),
        "librdkafka": libversion()[0],
        "topic": TOPIC,
        "topic_created": topic_created,
        "partition": 0,
        "replication_factor": 1,
        "offset": offset,
        "message_id": message_id,
    }
    output = json.dumps(report, indent=2) + "\n"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(output, encoding="utf-8")
    print(output, end="")


if __name__ == "__main__":
    main()
