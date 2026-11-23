"""Export and reload the trusted, versioned model bundle used for inference."""

import argparse
from importlib.metadata import version
import json
from math import isfinite
import os
from pathlib import Path
import pickle
import platform
import subprocess
import sys

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from .data import file_sha256
from .modeling import classify_scores, fraud_scores
from .schema import FEATURE_COLUMNS, validate_features


SCHEMA_VERSION = "1"
CLASS_MAPPING = {"legitimate": 0, "fraud": 1}
DECISION_RULE = "fraud_score >= threshold"
SCORE_ATOL = 1e-12
SCORE_RTOL = 0.0
MODEL_DEPENDENCIES = ("scikit-learn", "numpy", "pandas", "scipy", "joblib", "threadpoolctl")
RELEASE_FILES = (
    "model.pkl", "model_metadata.json", "metrics.json", "input_schema.json", "uv.lock", "parity_fixture.json",
)


def _runtime_versions() -> dict:
    return {
        "python": platform.python_version(),
        "dependencies": {name: version(name) for name in MODEL_DEPENDENCIES},
    }


def _input_schema() -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "feature_columns": list(FEATURE_COLUMNS),
        "features": [
            {"name": name, "type": "number", "finite": True, **({"minimum": 0} if name in {"Time", "Amount"} else {})}
            for name in FEATURE_COLUMNS
        ],
    }


def _json_bytes(data: dict) -> bytes:
    return (json.dumps(data, indent=2, allow_nan=False) + "\n").encode("utf-8")


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _check_pipeline(pipeline: Pipeline) -> None:
    if not isinstance(pipeline, Pipeline) or not callable(getattr(pipeline, "predict_proba", None)):
        raise ValueError("Expected a fitted scikit-learn prediction pipeline")
    first_estimator = next((step for _, step in pipeline.steps if step not in (None, "passthrough")), None)
    if tuple(getattr(first_estimator, "feature_names_in_", ())) != FEATURE_COLUMNS:
        raise ValueError("Fitted pipeline feature order differs from the schema")
    if tuple(getattr(pipeline, "classes_", ())) != (0, 1):
        raise ValueError("Fitted pipeline class labels differ from the schema")


def score_bundle(bundle: dict, features: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Validate ordered predictors and return fraud scores and threshold decisions."""
    scores = fraud_scores(bundle["pipeline"], features)
    return scores, classify_scores(scores, bundle["threshold"])


def export_bundle(
    release_dir: Path,
    pipeline: Pipeline,
    threshold: float,
    metadata: dict,
    metrics: dict,
    parity_features: pd.DataFrame,
    lock_path: Path,
) -> dict:
    """Write a new immutable release and publish its checksums after all files exist."""
    release_dir = Path(release_dir)
    threshold = float(threshold)
    if not isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between zero and one")
    for key in ("model_version", "mlflow_run_id"):
        if not isinstance(metadata.get(key), str) or not metadata[key].strip():
            raise ValueError(f"Model metadata requires a nonempty {key}")
    if "pipeline" in metadata:
        raise ValueError("Model metadata reserves the pipeline key")
    _check_pipeline(pipeline)
    validate_features(parity_features)

    model_metadata = {
        "release_id": release_dir.name,
        **metadata,
        "schema_version": SCHEMA_VERSION,
        "feature_columns": list(FEATURE_COLUMNS),
        "class_mapping": CLASS_MAPPING,
        "positive_class": CLASS_MAPPING["fraud"],
        "threshold": threshold,
        "decision_rule": DECISION_RULE,
        "runtime": _runtime_versions(),
    }
    if model_metadata["release_id"] != release_dir.name:
        raise ValueError("Configured release ID differs from the release directory")
    metadata_bytes = _json_bytes(model_metadata)
    model_metadata = json.loads(metadata_bytes)
    bundle = {**model_metadata, "pipeline": pipeline}
    rows = parity_features.to_numpy(dtype=np.float64).tolist()
    parity_frame = pd.DataFrame(rows, columns=FEATURE_COLUMNS)
    scores, decisions = score_bundle(bundle, parity_frame)
    parity_fixture = {
        "feature_columns": list(FEATURE_COLUMNS),
        "rows": rows,
        "scores": scores.tolist(),
        "decisions": decisions.tolist(),
    }
    contents = {
        "model.pkl": pickle.dumps(bundle, protocol=pickle.HIGHEST_PROTOCOL),
        "model_metadata.json": metadata_bytes,
        "metrics.json": _json_bytes(metrics),
        "input_schema.json": _json_bytes(_input_schema()),
        "uv.lock": Path(lock_path).read_bytes(),
        "parity_fixture.json": _json_bytes(parity_fixture),
    }

    release_dir.mkdir(parents=True, exist_ok=False)
    digests = {}
    for name, content in contents.items():
        path = release_dir / name
        with path.open("xb") as stream:
            stream.write(content)
        digests[name] = file_sha256(path)
    manifest = "".join(f"{digests[name]}  {name}\n" for name in RELEASE_FILES)
    with (release_dir / "checksums.sha256").open("xb") as stream:
        stream.write(manifest.encode("ascii"))
    return {
        "release_dir": str(release_dir),
        "model_sha256": digests["model.pkl"],
        "model_bytes": len(contents["model.pkl"]),
    }


def _verify_checksums(release_dir: Path) -> None:
    lines = (release_dir / "checksums.sha256").read_text(encoding="ascii").splitlines()
    verified = set()
    for line in lines:
        digest, _, name = line.partition("  ")
        if name not in RELEASE_FILES or name in verified or len(digest) != 64:
            raise ValueError("Unexpected entry in release checksums")
        if file_sha256(release_dir / name) != digest:
            raise ValueError(f"Release checksum mismatch for {name}")
        verified.add(name)
    if verified != set(RELEASE_FILES):
        raise ValueError("Release checksums are incomplete")


def load_bundle(release_dir: Path) -> dict:
    """Load a release from the project's trusted export path after integrity checks."""
    release_dir = Path(release_dir)
    _verify_checksums(release_dir)
    metadata = _read_json(release_dir / "model_metadata.json")
    runtime = _runtime_versions()
    trained_runtime = metadata["runtime"]
    if trained_runtime["python"].split(".")[:2] != runtime["python"].split(".")[:2]:
        raise ValueError("Model was exported with a different Python major or minor version")
    if trained_runtime["dependencies"] != runtime["dependencies"]:
        raise ValueError("Model dependencies differ from the export environment")
    if (
        metadata["schema_version"] != SCHEMA_VERSION
        or tuple(metadata["feature_columns"]) != FEATURE_COLUMNS
        or metadata["class_mapping"] != CLASS_MAPPING
        or metadata["positive_class"] != CLASS_MAPPING["fraud"]
        or metadata["decision_rule"] != DECISION_RULE
        or not 0 <= metadata["threshold"] <= 1
        or _read_json(release_dir / "input_schema.json") != _input_schema()
    ):
        raise ValueError("Model metadata differs from the supported inference schema")

    with (release_dir / "model.pkl").open("rb") as stream:
        bundle = pickle.load(stream)
    if {key: value for key, value in bundle.items() if key != "pipeline"} != metadata:
        raise ValueError("Model pickle and readable metadata differ")
    _check_pipeline(bundle["pipeline"])
    return bundle


def verify_bundle(release_dir: Path) -> dict:
    """Check the reloaded model on the validation fixture shipped with its release."""
    release_dir = Path(release_dir)
    bundle = load_bundle(release_dir)
    fixture = _read_json(release_dir / "parity_fixture.json")
    features = pd.DataFrame(fixture["rows"], columns=fixture["feature_columns"])
    scores, decisions = score_bundle(bundle, features)
    expected_scores = np.asarray(fixture["scores"])
    if scores.shape != expected_scores.shape or not np.allclose(
        scores, expected_scores, atol=SCORE_ATOL, rtol=SCORE_RTOL
    ):
        raise ValueError("Reloaded model did not reproduce the exported scores")
    if not np.array_equal(decisions, fixture["decisions"]):
        raise ValueError("Reloaded model did not reproduce the exported decisions")
    try:
        score_bundle(bundle, features.iloc[:, ::-1])
    except ValueError:
        pass
    else:
        raise ValueError("Reloaded model accepted reordered features")
    return {
        "status": "passed",
        "model_version": bundle["model_version"],
        "records": len(features),
        "score_atol": SCORE_ATOL,
        "score_rtol": SCORE_RTOL,
        "max_absolute_score_difference": float(np.max(np.abs(scores - expected_scores))),
        "decisions_match": True,
        "feature_order_verified": True,
        "dependency_versions_verified": True,
        "pid": os.getpid(),
    }


def verify_bundle_in_subprocess(release_dir: Path) -> dict:
    """Run reload acceptance in a new interpreter using the project environment."""
    completed = subprocess.run(
        [sys.executable, "-B", "-m", "fraud_detection.artifacts", str(Path(release_dir).resolve())],
        capture_output=True,
        encoding="utf-8",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        timeout=120,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(f"Fresh-process model verification failed:\n{completed.stderr.strip()}")
    report = json.loads(completed.stdout)
    if report["status"] != "passed" or report["pid"] == os.getpid():
        raise RuntimeError("Model verification did not pass in a fresh process")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify a trusted model release and its parity fixture.")
    parser.add_argument("release_dir", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify_bundle(args.release_dir), indent=2))


if __name__ == "__main__":
    main()
