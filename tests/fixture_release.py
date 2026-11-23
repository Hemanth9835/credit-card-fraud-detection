"""Build a small synthetic model bundle for tests or CI."""

import argparse
import json
from pathlib import Path

import pandas as pd

from fraud_detection.artifacts import export_bundle
from fraud_detection.modeling import build_pipeline
from fraud_detection.schema import FEATURE_COLUMNS


ROOT = Path(__file__).resolve().parents[1]


def project_path(path: Path) -> Path:
    target = (ROOT / path).resolve()
    if not target.is_relative_to(ROOT):
        raise ValueError("Fixture paths must stay inside the project")
    return target


def create_fixture_release(release_dir: Path) -> dict:
    release_dir = project_path(release_dir)
    rows = []
    for index in range(12):
        row = dict.fromkeys(FEATURE_COLUMNS, 0.0)
        row.update(Time=float(index), V1=float(index - 6), Amount=float(index + 1))
        rows.append(row)
    features = pd.DataFrame(rows, columns=FEATURE_COLUMNS)
    labels = [0] * 6 + [1] * 6
    pipeline = build_pipeline("logistic_regression", seed=17).fit(features, labels)
    metadata = {
        "model_version": release_dir.name,
        "mlflow_run_id": "synthetic-ci-fixture",
        "algorithm": "logistic_regression",
    }
    result = export_bundle(release_dir, pipeline, 0.5, metadata, {"fixture_rows": len(rows)}, features, ROOT / "uv.lock")
    return {
        "release_dir": release_dir.relative_to(ROOT).as_posix(),
        "model_version": release_dir.name,
        "model_sha256": result["model_sha256"],
        "threshold": 0.5,
    }


def write_fixture_config(config_path: Path, release: dict, *, max_batch_size: int = 1000) -> None:
    config_path = project_path(config_path)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    with config_path.open("x", encoding="utf-8") as stream:
        stream.write("[serving]\n")
        for key in ("release_dir", "model_version", "model_sha256"):
            stream.write(f"{key} = {json.dumps(release[key])}\n")
        stream.write(f"max_batch_size = {max_batch_size}\n")
        stream.write('monitoring_snapshot = ".runtime/monitoring/latest.json"\n')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release_dir", type=Path)
    parser.add_argument("--serving-config", type=Path)
    args = parser.parse_args()
    result = create_fixture_release(args.release_dir)
    if args.serving_config:
        write_fixture_config(args.serving_config, result)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
