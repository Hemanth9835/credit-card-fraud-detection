"""Load the verified real development split and the separately reserved holdout."""

from dataclasses import dataclass
import json
from pathlib import Path
import tomllib

import numpy as np
import pandas as pd

from .data import PARTITION_COLUMNS, SOURCE_ROLES, file_sha256, split_generation_pool
from .schema import FEATURE_COLUMNS, LABEL_COLUMN, LABELED_COLUMNS, read_labeled_csv, separate_features_and_labels


@dataclass(frozen=True)
class DevelopmentData:
    X_train: pd.DataFrame
    y_train: pd.Series
    X_val: pd.DataFrame
    y_val: pd.Series
    identity: dict


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _project_path(root: Path, value: str | Path) -> Path:
    path = (root / value).resolve()
    _require(root in path.parents, f"Expected a path inside the project folder: {value}")
    return path


def _read_foundation(root: Path) -> tuple[dict, dict, dict]:
    with _project_path(root, "configs/foundation.toml").open("rb") as stream:
        config = tomllib.load(stream)["data"]
    report = json.loads(_project_path(root, config["validation_report"]).read_text(encoding="utf-8"))
    manifest = json.loads(
        _project_path(root, Path(config["bundle_dir"]) / "manifest.json").read_text(encoding="utf-8")
    )
    _require(report["status"] == "passed" and report["source_unchanged"], "Stage 1 data validation did not pass")
    _require(
        tuple(report["feature_columns"]) == tuple(manifest["predictors"]) == FEATURE_COLUMNS
        and tuple(manifest["columns"]) == LABELED_COLUMNS
        and report["target"] == manifest["target"] == LABEL_COLUMN,
        "Stage 1 data schema differs from the feature contract",
    )
    _require(
        report["source_sha256"] == manifest["source"]["sha256"] == manifest["source"]["sha256_after"]
        and report["source_rows"] == manifest["source"]["rows"]
        and report["source_fraud_count"] == manifest["source"]["fraud_count"]
        and report["source_partitions"] == manifest["source_partitions"],
        "Stage 1 source identity or partition totals differ from the bundle manifest",
    )
    for name in ("source_partitions.csv", "reference.csv", "holdout.csv"):
        _require(report["artifact_sha256"][name] == manifest["artifacts"][name]["sha256"], f"Stage 1 digest differs: {name}")
    return config, report, manifest


def load_development(root: Path) -> DevelopmentData:
    """Load model-selection rows identified by the Stage 1 split manifest."""
    root = root.resolve()
    config, report, manifest = _read_foundation(root)
    source_path = _project_path(root, config["source_csv"])
    split_path = _project_path(root, config["split_manifest"])
    partitions_path = _project_path(root, Path(config["bundle_dir"]) / "source_partitions.csv")
    source_hash = report["source_sha256"]
    split_hash = report["split_manifest_sha256"]
    partitions_hash = report["artifact_sha256"]["source_partitions.csv"]

    _require(source_path == _project_path(root, report["source_csv"]), "Stage 1 source path differs")
    _require(split_path == _project_path(root, report["split_manifest"]), "Stage 1 split path differs")
    _require(
        report["split_seed"] == config["split_seed"] and report["validation_fraction"] == config["validation_fraction"],
        "Configured split differs from the verified Stage 1 split",
    )
    _require(file_sha256(source_path) == source_hash, "Original CSV SHA-256 differs")
    _require(file_sha256(split_path) == split_hash, "Development split SHA-256 differs")
    _require(file_sha256(partitions_path) == partitions_hash, "Source partitions SHA-256 differs")

    partitions = pd.read_csv(partitions_path, dtype={"predictor_group": str})
    _require(tuple(partitions.columns) == PARTITION_COLUMNS, "Unexpected source partition columns")
    _require(
        np.array_equal(partitions["source_row_id"], np.arange(report["source_rows"])),
        "Source partition rows do not identify the original CSV in order",
    )
    _require(set(partitions["partition"]) == set(SOURCE_ROLES), "Unexpected source partition roles")
    group_assignments = partitions.loc[:, ["predictor_group", "partition"]].drop_duplicates()
    _require(not group_assignments["predictor_group"].duplicated().any(), "A predictor group crosses source roles")

    split = pd.read_csv(split_path, dtype={"predictor_group": str})
    expected = split_generation_pool(partitions, config["validation_fraction"], config["split_seed"])
    _require(split.equals(expected), "Development membership differs from the verified grouped generation split")

    # Account for the CSV header when selecting the original zero-based source rows.
    development_lines = set(split["source_row_id"] + 1)
    development = pd.read_csv(
        source_path,
        float_precision="round_trip",
        skiprows=lambda line: line != 0 and line not in development_lines,
    )
    _require(len(development) == len(split), "Development rows differ from the original CSV")
    features, labels = separate_features_and_labels(development.set_axis(split["source_row_id"], axis="index"))
    _require(np.array_equal(labels, split["class_label"]), "Development labels differ from source provenance")
    fingerprints = pd.util.hash_pandas_object(features, index=False)
    _require(
        np.array_equal(fingerprints.map(lambda value: f"{value:016x}"), split["predictor_group"]),
        "Development predictor groups differ from source provenance",
    )
    _require(file_sha256(source_path) == source_hash, "Original CSV changed during development loading")

    train = split.loc[split["split"].eq("train"), "source_row_id"]
    validation = split.loc[split["split"].eq("validation"), "source_row_id"]
    for role, row_ids in (("train", train), ("validation", validation)):
        expected_rows = report["development_split"][role]
        _require(
            len(row_ids) == expected_rows["rows"] and int(labels.loc[row_ids].sum()) == expected_rows["fraud_count"],
            f"Stage 1 totals differ for {role}",
        )

    return DevelopmentData(
        X_train=features.loc[train],
        y_train=labels.loc[train],
        X_val=features.loc[validation],
        y_val=labels.loc[validation],
        identity={
            "dataset_kind": "real",
            "source_sha256": source_hash,
            "source_rows": report["source_rows"],
            "source_fraud_count": report["source_fraud_count"],
            "split_manifest_sha256": split_hash,
            "source_partitions_sha256": partitions_hash,
            "reference_sha256": manifest["artifacts"]["reference.csv"]["sha256"],
            "holdout_sha256": manifest["artifacts"]["holdout.csv"]["sha256"],
            "split_seed": config["split_seed"],
            "validation_fraction": config["validation_fraction"],
            "train_rows": report["development_split"]["train"]["rows"],
            "train_fraud_count": report["development_split"]["train"]["fraud_count"],
            "validation_rows": report["development_split"]["validation"]["rows"],
            "validation_fraud_count": report["development_split"]["validation"]["fraud_count"],
            "holdout_rows": report["source_partitions"]["holdout"]["rows"],
            "holdout_fraud_count": report["source_partitions"]["holdout"]["fraud_count"],
        },
    )


def load_holdout(root: Path, data_identity: dict) -> tuple[pd.DataFrame, pd.Series]:
    """Load the frozen real holdout after the model and threshold have been selected."""
    root = root.resolve()
    config, report, manifest = _read_foundation(root)
    holdout_path = _project_path(root, Path(config["bundle_dir"]) / "holdout.csv")
    holdout_hash = manifest["artifacts"]["holdout.csv"]["sha256"]
    holdout_stats = report["source_partitions"]["holdout"]
    _require(
        data_identity["source_sha256"] == report["source_sha256"]
        and data_identity["split_manifest_sha256"] == report["split_manifest_sha256"]
        and data_identity["holdout_sha256"] == holdout_hash
        and data_identity["holdout_rows"] == holdout_stats["rows"]
        and data_identity["holdout_fraud_count"] == holdout_stats["fraud_count"],
        "Frozen holdout identity differs from the development source",
    )
    _require(file_sha256(holdout_path) == holdout_hash, "Frozen holdout SHA-256 differs")
    features, labels = separate_features_and_labels(read_labeled_csv(holdout_path))
    _require(
        len(labels) == holdout_stats["rows"] and int(labels.sum()) == holdout_stats["fraud_count"],
        "Frozen holdout row or fraud count differs",
    )
    _require(file_sha256(holdout_path) == holdout_hash, "Frozen holdout changed during loading")
    return features, labels
