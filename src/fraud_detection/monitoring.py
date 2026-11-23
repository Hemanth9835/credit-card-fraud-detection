"""Compare one drained Kafka replay with the frozen real reference."""

import argparse
from contextlib import closing
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sqlite3
import tempfile
import tomllib
from uuid import uuid4

import pandas as pd

from .artifacts import load_bundle, score_bundle
from .data import file_sha256
from .monitoring_metrics import evaluate_window
from .replay import REPLAY_SCENARIOS
from .schema import FEATURE_COLUMNS, read_labeled_csv
from .stream_events import IDENTIFIER_PATTERN
from .stream_kafka import LABELS_TOPIC, TRANSACTIONS_TOPIC, load_config


WINDOW_SIZE = 5_000
DRIFT_THRESHOLD = 0.05
MIN_WINDOW_FRAUDS = 5
PERFORMANCE_KEYS = ("precision", "recall", "f1", "average_precision", "roc_auc")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def project_path(root, path):
    path = (root / path).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Monitoring paths must stay inside the project")
    return path


def write_json(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    pending.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def read_receipt(path):
    receipt = read_json(path)
    counts = receipt["scenario_counts"]
    if set(counts) != set(REPLAY_SCENARIOS) or any(type(count) is not int or count <= 0 for count in counts.values()):
        raise ValueError("The receipt must include positive row counts for all three planned scenarios")
    total = sum(counts.values())
    if receipt["status"] != "passed" or receipt["acknowledged"] != {topic: total for topic in (TRANSACTIONS_TOPIC, LABELS_TOPIC)}:
        raise ValueError("The replay receipt must confirm all transaction and label deliveries")
    if re.fullmatch(IDENTIFIER_PATTERN, receipt["replay_id"]) is None:
        raise ValueError("Invalid replay ID in the receipt")
    return receipt


def read_predictions(db_path, receipt, model_version, threshold):
    with closing(sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True)) as database:
        records = pd.read_sql_query(
            """SELECT scenario, sequence, features_json, fraud_score, decision, class_label, threshold
               FROM joined_predictions WHERE replay_id = ? AND model_version = ? ORDER BY sequence""",
            database, params=(receipt["replay_id"], model_version),
        )
    if records.groupby("scenario").size().to_dict() != receipt["scenario_counts"]:
        raise ValueError("Stored predictions do not match the acknowledged replay. Let the consumers drain.")
    if records["sequence"].duplicated().any() or not records["threshold"].eq(threshold).all():
        raise ValueError("The replay contains repeated sequence numbers or a different model threshold")
    features = pd.DataFrame.from_records(records.pop("features_json").map(json.loads), columns=FEATURE_COLUMNS)
    return pd.concat([features, records], axis=1)


def scenario_reports(records, reference, reference_scores, threshold, scenario_sizes):
    reports = {}
    for scenario in REPLAY_SCENARIOS:
        rows = records.loc[records["scenario"].eq(scenario)]
        options = {"drift_threshold": DRIFT_THRESHOLD, "min_frauds": MIN_WINDOW_FRAUDS}
        windows = []
        for start in range(0, len(rows), WINDOW_SIZE):
            window = rows.iloc[start:start + WINDOW_SIZE]
            windows.append({
                "step": len(windows) + 1, "partial_window": len(window) < WINDOW_SIZE,
                "first_sequence": int(window["sequence"].iloc[0]), "last_sequence": int(window["sequence"].iloc[-1]),
                **evaluate_window(window, reference, reference_scores, threshold, **options),
            })
        reports[scenario] = {
            "full_scenario": len(rows) == scenario_sizes[scenario], "expected_full_rows": scenario_sizes[scenario],
            "summary": evaluate_window(rows, reference, reference_scores, threshold, **options), "windows": windows,
        }
    baseline = reports["baseline"]["summary"]["performance"]
    for report in reports.values():
        performance = report["summary"]["performance"]
        report["performance_change_from_baseline"] = {
            key: performance[key] - baseline[key] if performance[key] is not None and baseline[key] is not None else None
            for key in PERFORMANCE_KEYS
        }
    return reports


def numeric_metrics(result):
    metrics = {key: value for key, value in result.items() if type(value) in (int, float, bool)}
    for key, value in result["performance"].items():
        if value is not None:
            metrics["labeled_alert_rate" if key == "alert_rate" else key] = value
    metrics.update({f"ks_{key}": value for key, value in result["feature_ks"].items()})
    return {key: float(value) for key, value in metrics.items()}


def log_reports(report, receipt, tracking_uri):
    temp_dir = Path.cwd() / ".runtime/monitoring/tmp"
    temp_dir.mkdir(parents=True, exist_ok=True)
    tempfile.tempdir = str(temp_dir)
    os.environ.update(MLFLOW_DISABLE_TELEMETRY="true", MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT="true", MLFLOW_DISABLE_AGENT_HINT="true")
    import mlflow

    mlflow.set_tracking_uri(tracking_uri)
    experiment = mlflow.set_experiment("stage5-replay-monitoring")
    lineage = report["lineage"]
    comparison = {name: data["performance_change_from_baseline"] for name, data in report["scenarios"].items()}
    for scenario, result in report["scenarios"].items():
        details = {"scenario": scenario, "lineage": lineage, "result": result, "comparison": comparison}
        log_id = sha256(json.dumps(details, sort_keys=True, allow_nan=False).encode()).hexdigest()
        existing = mlflow.search_runs(
            experiment_ids=[experiment.experiment_id],
            filter_string=f"tags.monitoring_id = '{log_id}' AND attributes.status = 'FINISHED'",
            max_results=1, output_format="list",
        )
        if existing:
            result["mlflow_run_id"] = existing[0].info.run_id
            continue
        with mlflow.start_run(run_name=f"{receipt['replay_id']}:{scenario}", tags={
            "run_kind": "synthetic_replay_monitoring", "monitoring_id": log_id,
        }) as run:
            mlflow.log_params({**lineage, "scenario": scenario, "full_scenario": result["full_scenario"]})
            for window in result["windows"]:
                mlflow.log_metrics(numeric_metrics(window), step=window["step"])
            mlflow.log_metrics({f"scenario_{key}": value for key, value in numeric_metrics(result["summary"]).items()})
            mlflow.log_dict(details, "drift_and_performance.json")
            mlflow.log_dict(receipt, "replay_receipt.json")
            result["mlflow_run_id"] = run.info.run_id


def monitor(receipt_path):
    root = Path.cwd().resolve()
    receipt = read_receipt(project_path(root, receipt_path))
    config = load_config()
    serving_path = project_path(root, os.environ.get("FRAUD_SERVING_CONFIG", "configs/stage3.toml"))
    serving = tomllib.loads(serving_path.read_text(encoding="utf-8"))["serving"]
    release = project_path(root, serving["release_dir"])
    model_digest = file_sha256(release / "model.pkl")
    if model_digest != serving["model_sha256"]:
        raise ValueError("Selected model checksum differs from serving configuration")
    bundle = load_bundle(release)
    if bundle["model_version"] != config.model_version or bundle["threshold"] != config.threshold:
        raise ValueError("Monitoring bundle differs from the configured streaming model")
    reference_path = config.bundle_dir / "reference.csv"
    reference_digest = file_sha256(reference_path)
    manifest = read_json(config.bundle_dir / "manifest.json")
    if reference_digest != bundle["data_identity"]["reference_sha256"] or reference_digest != manifest["artifacts"]["reference.csv"]["sha256"]:
        raise ValueError("Real reference checksum differs from the frozen data identity")
    reference = read_labeled_csv(reference_path).loc[:, list(FEATURE_COLUMNS)]
    reference_scores, _ = score_bundle(bundle, reference)
    records = read_predictions(config.db_path, receipt, config.model_version, config.threshold)
    sizes = {setting["name"]: setting["rows"] for setting in manifest["scenario_settings"]}
    report = {"lineage": {
        "replay_id": receipt["replay_id"], "model_version": config.model_version, "model_sha256": model_digest,
        "threshold": config.threshold, "reference_sha256": reference_digest, "reference_rows": len(reference),
        "window_size": WINDOW_SIZE, "drift_threshold": DRIFT_THRESHOLD, "min_frauds": MIN_WINDOW_FRAUDS,
    }, "scenarios": scenario_reports(records, reference, reference_scores, config.threshold, sizes)}
    mlflow = tomllib.loads((root / "configs/foundation.toml").read_text(encoding="utf-8"))["mlflow"]
    log_reports(report, receipt, os.environ.get("FRAUD_MLFLOW_URL", f"http://127.0.0.1:{mlflow['port']}"))
    report_path = root / "reports/stage5" / f"{receipt['replay_id']}.json"
    write_json(report_path, report)
    windows = [
        {"scenario": name, "model_version": config.model_version,
         **{key: row[key] for key in ("record_count", "drift_alert", "label_coverage")}}
        for name, scenario in report["scenarios"].items() for row in scenario["windows"]
    ]
    write_json(project_path(root, serving["monitoring_snapshot"]), {"windows": windows[::-1][:10]})
    return report_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay_receipt", type=Path)
    args = parser.parse_args()
    print(monitor(args.replay_receipt))


if __name__ == "__main__":
    main()
