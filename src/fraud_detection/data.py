"""Source identity, partition provenance, and the deterministic development split."""

from dataclasses import dataclass
from hashlib import file_digest, sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api.types import is_integer_dtype

from .schema import FEATURE_COLUMNS, LABELED_COLUMNS, LABEL_COLUMN, read_labeled_csv


PARTITION_COLUMNS = ("source_row_id", "predictor_group", "partition", "class_label")
SOURCE_ROLES = ("generation", "reference", "holdout")
FIXTURE_ERRORS = {
    "invalid_missing_column.csv": "Expected ordered feature columns",
    "invalid_null.csv": "no missing values",
    "invalid_label.csv": "Class must contain only numeric labels",
    "invalid_amount.csv": "must be nonnegative",
}


@dataclass(frozen=True)
class DataConfig:
    source_csv: Path
    bundle_dir: Path
    validation_fraction: float
    split_seed: int


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _partition_summary(rows: pd.DataFrame) -> dict[str, int]:
    return {
        "rows": len(rows),
        "fraud_count": int(rows["class_label"].sum()),
        "predictor_groups": int(rows["predictor_group"].nunique()),
    }


def _validate_partitions(source: pd.DataFrame, partitions: pd.DataFrame) -> None:
    _require(tuple(partitions.columns) == PARTITION_COLUMNS, "Source partition columns differ")
    _require(
        is_integer_dtype(partitions["source_row_id"].dtype)
        and np.array_equal(partitions["source_row_id"], np.arange(len(source))),
        "Source row IDs must cover the original CSV exactly in order",
    )
    _require(set(partitions["partition"]) == set(SOURCE_ROLES), "Unexpected source partitions")
    _require(np.array_equal(partitions["class_label"], source[LABEL_COLUMN]), "Source labels differ")

    fingerprints = pd.util.hash_pandas_object(source.loc[:, list(FEATURE_COLUMNS)], index=False)
    expected_groups = fingerprints.map(lambda value: f"{value:016x}")
    _require(np.array_equal(partitions["predictor_group"], expected_groups), "Predictor groups differ")
    distinct = partitions.loc[:, ["predictor_group", "class_label", "partition"]].drop_duplicates()
    _require(
        not distinct["predictor_group"].duplicated().any(),
        "A predictor group crosses source roles or has contradictory labels",
    )


def split_generation_pool(partitions: pd.DataFrame, validation_fraction: float, seed: int) -> pd.DataFrame:
    """Select validation groups separately for each class in the generation pool."""
    _require(0 < validation_fraction < 1, "Validation fraction must be between zero and one")
    generation = partitions.loc[
        partitions["partition"].eq("generation"), ["source_row_id", "predictor_group", "class_label"]
    ].copy()
    group_labels = generation.loc[:, ["predictor_group", "class_label"]].drop_duplicates()
    _require(not group_labels["predictor_group"].duplicated().any(), "Generation group labels differ")
    _require(set(group_labels["class_label"]) == {0, 1}, "Generation must contain both classes")

    rng = np.random.default_rng(seed)
    validation_groups = set()
    for label in (0, 1):
        keys = group_labels.loc[group_labels["class_label"].eq(label), "predictor_group"].sort_values()
        count = round(len(keys) * validation_fraction)
        _require(0 < count < len(keys), f"Cannot split class {label} across training and validation")
        selected = rng.permutation(keys.to_numpy())[:count]
        validation_groups.update(selected)

    generation["split"] = np.where(generation["predictor_group"].isin(validation_groups), "validation", "train")
    return generation.sort_values("source_row_id").reset_index(drop=True)


def _verify_fixtures(bundle: Path) -> list[str]:
    fixtures = bundle / "ci_fixtures"
    read_labeled_csv(fixtures / "valid.csv")
    verified = ["valid.csv"]
    for name, expected_error in FIXTURE_ERRORS.items():
        try:
            read_labeled_csv(fixtures / name)
        except ValueError as exc:
            _require(expected_error in str(exc), f"Fixture {name} failed for an unexpected reason: {exc}")
        else:
            raise ValueError(f"Invalid fixture was accepted: {name}")
        verified.append(name)
    return verified


def validate_source_and_split(config: DataConfig) -> tuple[pd.DataFrame, dict]:
    """Verify the frozen bundle's real-data lineage, then derive the development split."""
    bundle = config.bundle_dir
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    _require(tuple(manifest["columns"]) == LABELED_COLUMNS, "Bundle schema differs from the source contract")
    _require(tuple(manifest["predictors"]) == FEATURE_COLUMNS, "Bundle feature order differs")
    _require(manifest["target"] == LABEL_COLUMN, "Bundle label differs")

    source_identity = manifest["source"]
    source_hash = file_sha256(config.source_csv)
    _require(source_hash == source_identity["sha256"] == source_identity["sha256_after"], "Source SHA-256 differs")
    source = read_labeled_csv(config.source_csv)
    _require(len(source) == source_identity["rows"], "Source row count differs")
    _require(int(source[LABEL_COLUMN].sum()) == source_identity["fraud_count"], "Source fraud count differs")

    artifact_names = [
        "source_partitions.csv", "reference.csv", "holdout.csv", "synthetic_metadata.csv",
        *(f"ci_fixtures/{name}" for name in ["valid.csv", *FIXTURE_ERRORS]),
    ]
    artifact_hashes = {name: file_sha256(bundle / name) for name in artifact_names}
    for name, digest in artifact_hashes.items():
        _require(digest == manifest["artifacts"][name]["sha256"], f"Bundle SHA-256 differs for {name}")

    partitions = pd.read_csv(bundle / "source_partitions.csv", dtype={"predictor_group": str})
    _validate_partitions(source, partitions)
    source_summaries = {
        role: _partition_summary(partitions.loc[partitions["partition"].eq(role)]) for role in SOURCE_ROLES
    }
    _require(source_summaries == manifest["source_partitions"], "Source partition totals differ")

    for role in ("reference", "holdout"):
        frozen = read_labeled_csv(bundle / f"{role}.csv")
        selected = source.loc[partitions["partition"].eq(role)]
        _require(np.array_equal(frozen.to_numpy(), selected.to_numpy()), f"Frozen {role} differs from source rows")

    metadata = pd.read_csv(bundle / "synthetic_metadata.csv")
    parents = metadata["source_row_id"]
    _require(
        len(metadata) == manifest["synthetic_rows"]
        and metadata["synthetic_row_id"].notna().all()
        and metadata["synthetic_row_id"].is_unique
        and np.array_equal(metadata["master_row_index"], np.arange(len(metadata))),
        "Synthetic metadata does not identify each master row exactly once",
    )
    _require(is_integer_dtype(parents.dtype) and parents.between(0, len(source) - 1).all(), "Invalid synthetic parents")
    _require(metadata["is_synthetic"].eq(1).all(), "Metadata contains non-synthetic rows")
    _require(metadata["source_partition"].eq("generation").all(), "Unexpected synthetic provenance roles")
    _require(partitions.iloc[parents]["partition"].eq("generation").all(), "Synthetic parents leave the generation pool")

    verified_fixtures = _verify_fixtures(bundle)
    split = split_generation_pool(partitions, config.validation_fraction, config.split_seed)
    distinct_groups = split.loc[:, ["predictor_group", "split"]].drop_duplicates()
    _require(not distinct_groups["predictor_group"].duplicated().any(), "A group crosses train and validation")
    _require(len(split) == source_summaries["generation"]["rows"], "Development coverage differs")
    for role in ("train", "validation"):
        _require(set(split.loc[split["split"].eq(role), "class_label"]) == {0, 1}, f"{role} must contain both classes")

    _require(file_sha256(config.source_csv) == source_hash, "Source changed during validation")
    return split, {
        "status": "passed",
        "feature_columns": list(FEATURE_COLUMNS),
        "target": LABEL_COLUMN,
        "source_sha256": source_hash,
        "source_rows": len(source),
        "source_fraud_count": int(source[LABEL_COLUMN].sum()),
        "source_unchanged": True,
        "source_partitions": source_summaries,
        "artifact_sha256": artifact_hashes,
        "synthetic_parents_confirmed_in_generation": len(metadata),
        "verified_fixtures": verified_fixtures,
        "split_seed": config.split_seed,
        "validation_fraction": config.validation_fraction,
        "development_split": {
            role: _partition_summary(split.loc[split["split"].eq(role)]) for role in ("train", "validation")
        },
        "source_group_overlap": 0,
        "train_validation_group_overlap": 0,
    }


def encode_split_csv(split: pd.DataFrame) -> tuple[bytes, str]:
    content = split.to_csv(index=False, lineterminator="\n").encode("utf-8")
    return content, sha256(content).hexdigest()
