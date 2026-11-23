"""Persist stream events and expose their recoverable prediction/label joins."""

from __future__ import annotations

from contextlib import nullcontext
import json
from math import isclose
from pathlib import Path
import sqlite3
from time import monotonic, sleep
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from .stream_events import LabelEvent, PredictionEvent


DB_TIMEOUT_SECONDS = 30.0
SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    replay_id TEXT NOT NULL,
    event_id TEXT NOT NULL,
    model_version TEXT NOT NULL,
    synthetic_row_id TEXT NOT NULL,
    emitted_at TEXT NOT NULL,
    scenario TEXT NOT NULL,
    batch_id INTEGER NOT NULL,
    sequence INTEGER NOT NULL,
    features_json TEXT NOT NULL,
    fraud_score REAL NOT NULL CHECK (fraud_score BETWEEN 0 AND 1),
    decision INTEGER NOT NULL CHECK (decision IN (0, 1)),
    threshold REAL NOT NULL CHECK (threshold BETWEEN 0 AND 1),
    scoring_latency_ms REAL NOT NULL CHECK (scoring_latency_ms >= 0),
    source_topic TEXT NOT NULL,
    source_partition INTEGER NOT NULL,
    source_offset INTEGER NOT NULL,
    recorded_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    PRIMARY KEY (replay_id, event_id, model_version)
);

CREATE INDEX IF NOT EXISTS predictions_window_order
ON predictions (replay_id, scenario, model_version, sequence);

CREATE TABLE IF NOT EXISTS labels (
    replay_id TEXT NOT NULL,
    event_id TEXT NOT NULL,
    class_label INTEGER NOT NULL CHECK (class_label IN (0, 1)),
    source_topic TEXT NOT NULL,
    source_partition INTEGER NOT NULL,
    source_offset INTEGER NOT NULL,
    recorded_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    PRIMARY KEY (replay_id, event_id)
);

CREATE TABLE IF NOT EXISTS rejections (
    consumer_role TEXT NOT NULL,
    topic TEXT NOT NULL,
    partition INTEGER NOT NULL,
    "offset" INTEGER NOT NULL,
    reason TEXT NOT NULL,
    payload BLOB,
    recorded_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    PRIMARY KEY (consumer_role, topic, partition, "offset")
);

CREATE VIEW IF NOT EXISTS joined_predictions AS
SELECT prediction.*, label.class_label,
       label.source_topic AS label_source_topic,
       label.source_partition AS label_source_partition,
       label.source_offset AS label_source_offset,
       label.recorded_at AS label_recorded_at
FROM predictions AS prediction
LEFT JOIN labels AS label USING (replay_id, event_id);
"""


class EventConflict(ValueError):
    """An existing event identity has conflicting data."""


def _enable_wal(db: sqlite3.Connection) -> None:
    deadline = monotonic() + DB_TIMEOUT_SECONDS
    while True:
        try:
            mode = db.execute("PRAGMA journal_mode=WAL").fetchone()[0]
        except sqlite3.OperationalError as exc:
            # SQLite can skip its busy handler when two connections first change journal mode.
            primary_code = exc.sqlite_errorcode & 0xFF
            if primary_code not in {sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED} or monotonic() >= deadline:
                raise
            sleep(0.05)
        else:
            if mode != "wal":
                raise RuntimeError("The stream event database requires SQLite WAL mode")
            return


def open_store(path: Path) -> sqlite3.Connection:
    """Open the durable event store with settings suitable for both consumers."""
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=DB_TIMEOUT_SECONDS)
    db.row_factory = sqlite3.Row
    try:
        _enable_wal(db)
        db.execute("PRAGMA synchronous=FULL")
        db.executescript(SCHEMA)
    except BaseException:
        db.close()
        raise
    return db


def record_prediction(
    db: sqlite3.Connection, event: PredictionEvent, *, topic: str, partition: int, offset: int, commit: bool = True
) -> Literal["inserted", "duplicate"]:
    """Persist the first observation for a prediction identity and check retries."""
    identity = (event.replay_id, event.event_id, event.model_version)
    features = json.dumps(event.features, separators=(",", ":"), allow_nan=False)
    with db if commit else nullcontext():
        inserted = db.execute(
            """
            INSERT INTO predictions (
                replay_id, event_id, model_version, synthetic_row_id, emitted_at, scenario, batch_id,
                sequence, features_json, fraud_score, decision, threshold, scoring_latency_ms,
                source_topic, source_partition, source_offset
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (replay_id, event_id, model_version) DO NOTHING
            """,
            (*identity, event.synthetic_row_id, event.emitted_at, event.scenario, event.batch_id,
             event.sequence, features, event.fraud_score, event.decision, event.threshold,
             event.scoring_latency_ms, topic, partition, offset),
        )
        if inserted.rowcount:
            return "inserted"

        existing = db.execute(
            """
            SELECT synthetic_row_id, scenario, batch_id, sequence, features_json, fraud_score, decision, threshold
            FROM predictions WHERE replay_id = ? AND event_id = ? AND model_version = ?
            """,
            identity,
        ).fetchone()
        stable_fields = ("synthetic_row_id", "scenario", "batch_id", "sequence", "decision", "threshold")
        if (
            any(existing[name] != getattr(event, name) for name in stable_fields)
            or json.loads(existing["features_json"]) != event.features
            or not isclose(existing["fraud_score"], event.fraud_score, rel_tol=0, abs_tol=1e-12)
        ):
            raise EventConflict("Conflicting prediction for the existing replay/event/model identity")
        return "duplicate"


def record_label(
    db: sqlite3.Connection, event: LabelEvent, *, topic: str, partition: int, offset: int, commit: bool = True
) -> Literal["inserted", "duplicate"]:
    """Persist the independent ground-truth label for a transaction."""
    identity = (event.replay_id, event.event_id)
    with db if commit else nullcontext():
        inserted = db.execute(
            """
            INSERT INTO labels (replay_id, event_id, class_label, source_topic, source_partition, source_offset)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT (replay_id, event_id) DO NOTHING
            """,
            (*identity, event.Class, topic, partition, offset),
        )
        if inserted.rowcount:
            return "inserted"

        existing = db.execute(
            "SELECT class_label FROM labels WHERE replay_id = ? AND event_id = ?", identity
        ).fetchone()
        if existing["class_label"] != event.Class:
            raise EventConflict("Conflicting Class label for the existing replay/event identity")
        return "duplicate"


def record_rejection(
    db: sqlite3.Connection, *, consumer_role: str, topic: str, partition: int,
    offset: int, reason: str, payload: bytes | None, commit: bool = True
) -> None:
    """Commit rejection evidence for this Kafka position before its offset advances."""
    with db if commit else nullcontext():
        db.execute(
            """
            INSERT INTO rejections (consumer_role, topic, partition, "offset", reason, payload)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT (consumer_role, topic, partition, "offset") DO NOTHING
            """,
            (consumer_role, topic, partition, offset, reason, payload),
        )
