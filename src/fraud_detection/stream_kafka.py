"""Configure the local replay and manage the three single-partition topics."""

import argparse
from dataclasses import dataclass
import json
from math import isfinite
import os
from pathlib import Path
import tomllib
from urllib.parse import urlsplit

from confluent_kafka import KafkaError, KafkaException, TopicPartition
from confluent_kafka.admin import AdminClient, NewTopic


TRANSACTIONS_TOPIC = "transactions"
LABELS_TOPIC = "labels"
PREDICTIONS_TOPIC = "predictions"
TOPICS = (TRANSACTIONS_TOPIC, LABELS_TOPIC, PREDICTIONS_TOPIC)
CONSUMER_BATCH_SIZE = 64


@dataclass(frozen=True)
class StreamConfig:
    bootstrap_servers: str
    bundle_dir: Path
    db_path: Path
    api_base_url: str
    model_version: str
    threshold: float
    scorer_group: str
    monitor_group: str
    rate: float
    kafka_timeout: float
    api_timeout: float


def load_config(config_path: Path | None = None) -> StreamConfig:
    root = Path.cwd().resolve()

    def project_path(value: str | Path) -> Path:
        path = (root / value).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"Path must stay inside the project: {value}")
        return path

    def read_toml(path: str | Path) -> dict:
        with project_path(path).open("rb") as stream:
            return tomllib.load(stream)

    stream = read_toml(config_path or "configs/stage4.toml")["stream"]
    foundation = read_toml("configs/foundation.toml")
    serving = read_toml(os.environ.get("FRAUD_SERVING_CONFIG", "configs/stage3.toml"))["serving"]
    metadata = json.loads(project_path(Path(serving["release_dir"]) / "model_metadata.json").read_text(encoding="utf-8"))
    threshold = metadata["threshold"]
    if metadata["model_version"] != serving["model_version"] or not 0 <= threshold <= 1:
        raise ValueError("Streaming model identity differs from the selected serving release")
    api_base_url = os.environ.get("FRAUD_SCORING_URL", stream["api_base_url"]).rstrip("/")
    api = urlsplit(api_base_url)
    if api.scheme not in {"http", "https"} or not api.hostname or api.username or api.password or api.query or api.fragment:
        raise ValueError("Configure an HTTP base URL for the scoring API")
    if not all(type(stream[key]) in (int, float) and isfinite(stream[key]) and stream[key] > 0 for key in ("rate", "kafka_timeout", "api_timeout")):
        raise ValueError("Replay rate and timeouts must be positive finite numbers")
    scorer_group, monitor_group = stream["scorer_group"], stream["monitor_group"]
    if not scorer_group or not monitor_group or scorer_group == monitor_group:
        raise ValueError("Configure separate scorer and monitor consumer groups")

    return StreamConfig(
        bootstrap_servers=os.environ.get(
            "FRAUD_KAFKA_BOOTSTRAP", stream.get("bootstrap_servers", foundation["kafka"]["bootstrap_servers"])
        ),
        bundle_dir=project_path(foundation["data"]["bundle_dir"]),
        db_path=project_path(os.environ.get("FRAUD_STREAM_DB", stream["db_path"])),
        api_base_url=api_base_url,
        model_version=serving["model_version"],
        threshold=threshold,
        scorer_group=scorer_group,
        monitor_group=monitor_group,
        rate=float(stream["rate"]),
        kafka_timeout=float(stream["kafka_timeout"]),
        api_timeout=float(stream["api_timeout"]),
    )


def consumer_config(config: StreamConfig, group_id: str) -> dict:
    return {
        "bootstrap.servers": config.bootstrap_servers,
        "group.id": group_id,
        "auto.offset.reset": "earliest",
        "enable.auto.commit": False,
        "enable.auto.offset.store": False,
        "allow.auto.create.topics": False,
    }


def commit_offsets(consumer, messages) -> None:
    expected = {}
    for message in messages:
        partition = (message.topic(), message.partition())
        expected[partition] = max(expected.get(partition, 0), message.offset() + 1)
    requested = [TopicPartition(topic, partition, offset) for (topic, partition), offset in expected.items()]
    committed = consumer.commit(offsets=requested, asynchronous=False)
    if not committed or len(committed) != len(expected):
        raise RuntimeError("Kafka did not return one committed offset per processed partition")
    for offset in committed:
        if offset.error is not None:
            raise KafkaException(offset.error)
    if {(offset.topic, offset.partition): offset.offset for offset in committed} != expected:
        raise RuntimeError("Committed offsets differ from the processed Kafka batch")


def ensure_topics(config: StreamConfig) -> dict:
    admin = AdminClient({"bootstrap.servers": config.bootstrap_servers})
    timeout = config.kafka_timeout
    metadata = admin.list_topics(timeout=timeout)
    if len(metadata.brokers) != 1:
        raise RuntimeError("The demo requires one Kafka broker")
    missing = [NewTopic(name, num_partitions=1, replication_factor=1) for name in TOPICS if name not in metadata.topics]
    if missing:
        results = admin.create_topics(missing, request_timeout=timeout, operation_timeout=timeout)
        for result in results.values():
            try:
                result.result(timeout=timeout)
            except KafkaException as error:
                if error.args[0].code() != KafkaError.TOPIC_ALREADY_EXISTS:
                    raise

    topics = {}
    for name in TOPICS:
        topic = admin.list_topics(name, timeout=timeout).topics[name]
        if topic.error is not None or set(topic.partitions) != {0} or len(topic.partitions[0].replicas) != 1:
            raise RuntimeError(f"Kafka topic {name} requires one partition and one replica")
        topics[name] = {"partitions": 1, "replication_factor": 1}
    return {"broker_count": len(metadata.brokers), "cluster_id": metadata.cluster_id, "topics": topics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    print(json.dumps(ensure_topics(load_config(args.config)), indent=2))


if __name__ == "__main__":
    main()
