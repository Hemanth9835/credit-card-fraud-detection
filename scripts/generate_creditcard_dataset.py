"""Create reproducible credit-card stress-test CSVs without changing the source.

Requires numpy and pandas. The synthetic corpus is for pipeline and drift tests,
not independent model evaluation. All synthetic parents come from one source
partition; exact predictor duplicates are kept together before sampling.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
COLUMNS = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount", "Class"]
PREDICTORS = COLUMNS[:-1]
V_COLUMNS = [f"V{i}" for i in range(1, 29)]
SHIFT_DIRECTIONS = {"V1": 1.0, "V4": 1.0, "V14": -1.0}
SCENARIOS = [
    "baseline", "mild_feature_drift", "strong_feature_drift",
    "fraud_rate_drift", "gradual_drift",
]
SEED = 20261123


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_schema(frame: pd.DataFrame) -> list[str]:
    """Return useful errors for clean data and deliberate CI failure fixtures."""
    errors = []
    if list(frame.columns) != COLUMNS:
        errors.append("schema: expected original 31 columns in their original order")
    if frame.isna().any().any():
        errors.append("missing_values: nulls are not permitted")
    numeric = frame.apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        errors.append("numeric_values: all values must be numeric and finite")
    if "Class" in frame and not frame["Class"].isin([0, 1]).all():
        errors.append("class_values: Class must be 0 or 1")
    for column in ["Time", "Amount"]:
        if column in numeric and (numeric[column] < 0).any():
            errors.append(f"{column.lower()}_range: {column} must be nonnegative")
    return errors


def split_source(source: pd.DataFrame, seed: int) -> pd.DataFrame:
    fingerprints = pd.util.hash_pandas_object(source[PREDICTORS], index=False)
    groups = pd.DataFrame({"predictor_group": fingerprints, "Class": source["Class"]})
    unique_pairs = groups.drop_duplicates()
    if unique_pairs["predictor_group"].duplicated().any():
        raise ValueError("Identical predictor groups contain contradictory labels")
    unique_groups = unique_pairs.drop_duplicates("predictor_group")
    rng = np.random.default_rng(seed + 1)
    assignment = {}
    for label in [0, 1]:
        keys = unique_groups.loc[unique_groups["Class"].eq(label), "predictor_group"].to_numpy().copy()
        rng.shuffle(keys)
        n_reference = int(round(len(keys) * 0.20))
        n_holdout = int(round(len(keys) * 0.20))
        n_generation = len(keys) - n_reference - n_holdout
        for role, subset in [
            ("generation", keys[:n_generation]),
            ("reference", keys[n_generation:n_generation + n_reference]),
            ("holdout", keys[n_generation + n_reference:]),
        ]:
            assignment.update({int(key): role for key in subset})
    return pd.DataFrame({
        "source_row_id": np.arange(len(source)),
        "predictor_group": [f"{int(value):016x}" for value in fingerprints],
        "partition": [assignment[int(value)] for value in fingerprints],
        "class_label": source["Class"].to_numpy(),
    })


def fit_scales(pool: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series]:
    scale = (pool[V_COLUMNS].quantile(0.75) - pool[V_COLUMNS].quantile(0.25)) / 1.349
    scale = scale.where(scale > 0, pool[V_COLUMNS].std()).fillna(1.0)
    scale = scale.where(scale > 0, 1.0)
    return scale, pool[V_COLUMNS].min(), pool[V_COLUMNS].max()


def sample_baseline(
    pool: pd.DataFrame,
    rng: np.random.Generator,
    scale: pd.Series,
    minima: pd.Series,
    maxima: pd.Series,
    fraud_count: int,
) -> tuple[pd.DataFrame, np.ndarray]:
    # Five balanced blocks keep exactly seven frauds per gradual 4,000-row batch.
    if fraud_count % 5:
        raise ValueError("fraud_count must be divisible by five")
    parent_blocks = []
    for _ in range(5):
        n_fraud = fraud_count // 5
        selected = np.concatenate([
            rng.choice(pool.index[pool["Class"].eq(0)], 4000 - n_fraud, replace=True),
            rng.choice(pool.index[pool["Class"].eq(1)], n_fraud, replace=True),
        ])
        rng.shuffle(selected)
        parent_blocks.append(selected)
    parents = np.concatenate(parent_blocks)
    result = pool.loc[parents, COLUMNS].reset_index(drop=True).copy()
    noise = np.clip(rng.normal(size=(len(result), len(V_COLUMNS))), -3.0, 3.0)
    jittered = result[V_COLUMNS].to_numpy() + noise * scale.to_numpy() * 0.005
    result[V_COLUMNS] = np.clip(jittered, minima.to_numpy(), maxima.to_numpy())
    amount = result["Amount"].to_numpy()
    log_noise = np.clip(rng.normal(0.0, 0.01, len(result)), -0.03, 0.03)
    jittered_amount = np.expm1(np.log1p(amount) + log_noise)
    jittered_amount[amount == 0] = 0
    result["Amount"] = np.minimum(
        np.maximum(np.round(jittered_amount, 2), 0), float(pool["Amount"].max())
    )
    result["Class"] = result["Class"].astype("int64")
    return result[COLUMNS], parents


def apply_drift(
    baseline: pd.DataFrame,
    strength: float,
    amount_multiplier: float,
    scale: pd.Series,
    minima: pd.Series,
    maxima: pd.Series,
    amount_max: float,
) -> pd.DataFrame:
    result = baseline.copy()
    for column, direction in SHIFT_DIRECTIONS.items():
        result[column] = np.clip(
            baseline[column] + direction * strength * scale[column],
            minima[column], maxima[column],
        )
    result["Amount"] = np.clip(
        np.round(baseline["Amount"] * amount_multiplier, 2), 0, amount_max
    )
    return result


def build_scenarios(pool: pd.DataFrame, seed: int):
    scale, minima, maxima = fit_scales(pool)
    amount_max = float(pool["Amount"].max())
    rng = np.random.default_rng(seed + 2)
    baseline, parents = sample_baseline(pool, rng, scale, minima, maxima, 35)
    prior, prior_parents = sample_baseline(pool, rng, scale, minima, maxima, 200)
    gradual = baseline.copy()
    gradual_strengths = np.repeat([0.05, 0.15, 0.35, 0.60, 0.90], 4000)
    gradual_multipliers = np.repeat([1.05, 1.15, 1.35, 1.60, 1.90], 4000)
    for batch in range(5):
        start, end = batch * 4000, (batch + 1) * 4000
        gradual.iloc[start:end] = apply_drift(
            baseline.iloc[start:end], float(gradual_strengths[start]),
            float(gradual_multipliers[start]), scale, minima, maxima, amount_max,
        ).to_numpy()
    gradual["Class"] = gradual["Class"].astype("int64")
    datasets = {
        "baseline": baseline,
        "mild_feature_drift": apply_drift(baseline, 0.25, 1.20, scale, minima, maxima, amount_max),
        "strong_feature_drift": apply_drift(baseline, 1.00, 2.00, scale, minima, maxima, amount_max),
        "fraud_rate_drift": prior,
        "gradual_drift": gradual,
    }
    metadata_parts = []
    for number, name in enumerate(SCENARIOS):
        row_indexes = np.arange(number * 20000, (number + 1) * 20000)
        strength = {
            "baseline": 0.0, "mild_feature_drift": 0.25,
            "strong_feature_drift": 1.0, "fraud_rate_drift": 0.0,
            "gradual_drift": gradual_strengths,
        }[name]
        multiplier = {
            "baseline": 1.0, "mild_feature_drift": 1.20,
            "strong_feature_drift": 2.0, "fraud_rate_drift": 1.0,
            "gradual_drift": gradual_multipliers,
        }[name]
        metadata_parts.append(pd.DataFrame({
            "synthetic_row_id": [f"syn_{i + 1:08d}" for i in row_indexes],
            "master_row_index": row_indexes,
            "scenario": name,
            "batch_id": np.repeat(np.arange(1, 6), 4000) if name == "gradual_drift" else 1,
            "source_row_id": prior_parents if name == "fraud_rate_drift" else parents,
            "source_partition": "generation",
            "is_synthetic": 1,
            "drift_strength": strength,
            "amount_multiplier": multiplier,
        }))
    parameters = {
        "v_jitter_scale": 0.005, "v_jitter_standard_normal_clip": [-3, 3],
        "log1p_amount_jitter_sd": 0.01, "log1p_amount_jitter_clip": [-0.03, 0.03],
        "feature_shift_directions": SHIFT_DIRECTIONS,
        "robust_scale": {k: float(v) for k, v in scale.items()},
        "v_minimum": {k: float(v) for k, v in minima.items()},
        "v_maximum": {k: float(v) for k, v in maxima.items()},
        "amount_maximum": amount_max,
        "gradual_strengths": [0.05, 0.15, 0.35, 0.60, 0.90],
        "gradual_amount_multipliers": [1.05, 1.15, 1.35, 1.60, 1.90],
        "time_policy": "Source elapsed-seconds value retained; replay ordering exists only in metadata",
    }
    return datasets, pd.concat(metadata_parts, ignore_index=True), parameters


def ks_distance(left: np.ndarray, right: np.ndarray) -> float:
    left, right = np.sort(left), np.sort(right)
    points = np.unique(np.concatenate([left, right]))
    return float(np.max(np.abs(
        np.searchsorted(left, points, side="right") / len(left)
        - np.searchsorted(right, points, side="right") / len(right)
    )))


def write_csv(frame: pd.DataFrame, path: Path, artifacts: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, float_format="%.17g", lineterminator="\n")
    artifacts[path.as_posix()] = {
        "rows": len(frame), "columns": len(frame.columns),
        "bytes": path.stat().st_size, "sha256": sha256_file(path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(r"C:\Users\heman\Downloads\creditcard.csv\creditcard.csv"))
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "creditcard_synthetic_v1")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--overwrite", action="store_true", help="Replace generated artifacts in the selected output directory")
    args = parser.parse_args()
    source_path, output = args.source.resolve(), args.output_dir.resolve()
    if not source_path.is_file():
        raise FileNotFoundError(source_path)
    if source_path == output or output in source_path.parents:
        raise ValueError("Output directory must not contain the source CSV")
    if (output / "creditcard_synthetic_100000.csv").exists() and not args.overwrite:
        raise FileExistsError("Dataset already exists. Select another output directory or use --overwrite")
    output.mkdir(parents=True, exist_ok=True)
    before = sha256_file(source_path)
    source = pd.read_csv(source_path, float_precision="round_trip")
    errors = check_schema(source)
    if errors:
        raise ValueError(f"Source validation failed: {errors}")
    print(f"Source verified: {len(source):,} rows, SHA-256 {before}", flush=True)
    partitions = split_source(source, args.seed)
    pool = source.loc[partitions["partition"].eq("generation")]
    reference = source.loc[partitions["partition"].eq("reference")]
    holdout = source.loc[partitions["partition"].eq("holdout")]
    print(f"Source split: generation={len(pool):,}, reference={len(reference):,}, holdout={len(holdout):,}", flush=True)
    datasets, metadata, parameters = build_scenarios(pool, args.seed)
    # Repeat generation in memory: verifies the seed actually reproduces all rows.
    repeat, repeat_metadata, _ = build_scenarios(pool, args.seed)
    for name in SCENARIOS:
        pd.testing.assert_frame_equal(datasets[name], repeat[name], check_exact=True)
        errors = check_schema(datasets[name])
        if errors:
            raise ValueError(f"Invalid generated scenario {name}: {errors}")
    pd.testing.assert_frame_equal(metadata, repeat_metadata, check_exact=True)
    del repeat, repeat_metadata
    master = pd.concat([datasets[name] for name in SCENARIOS], ignore_index=True)
    if len(master) != 100000 or master.duplicated().any():
        raise ValueError("Expected 100,000 distinct clean synthetic rows")
    artifacts = {}
    write_csv(master, output / "creditcard_synthetic_100000.csv", artifacts)
    write_csv(metadata, output / "synthetic_metadata.csv", artifacts)
    write_csv(partitions, output / "source_partitions.csv", artifacts)
    write_csv(reference, output / "reference.csv", artifacts)
    write_csv(holdout, output / "holdout.csv", artifacts)
    for name, frame in datasets.items():
        write_csv(frame, output / "scenarios" / f"{name}.csv", artifacts)
        print(f"Saved {name}: {len(frame):,} rows, {int(frame['Class'].sum())} frauds", flush=True)
    fixture_rng = np.random.default_rng(args.seed + 3)
    baseline = datasets["baseline"]
    # Deliberately enriched fixture guarantees both classes in small CI runs.
    fixture_indices = np.concatenate([
        fixture_rng.choice(baseline.index[baseline["Class"].eq(0)], 950, replace=False),
        fixture_rng.choice(baseline.index[baseline["Class"].eq(1)], 50, replace=True),
    ])
    fixture_rng.shuffle(fixture_indices)
    valid = baseline.loc[fixture_indices].reset_index(drop=True).copy()
    fixtures = {"valid": valid, "invalid_missing_column": valid.drop(columns=["V14"])}
    fixtures["invalid_null"] = valid.copy()
    fixtures["invalid_null"].loc[0, "V1"] = np.nan
    fixtures["invalid_label"] = valid.copy()
    fixtures["invalid_label"].loc[0, "Class"] = 2
    fixtures["invalid_amount"] = valid.copy()
    fixtures["invalid_amount"].loc[0, "Amount"] = -1.0
    for name, frame in fixtures.items():
        actual_errors = check_schema(frame)
        if (name == "valid") != (not actual_errors):
            raise ValueError(f"Unexpected CI fixture result {name}: {actual_errors}")
        write_csv(frame, output / "ci_fixtures" / f"{name}.csv", artifacts)
    metrics = []
    for name, frame in datasets.items():
        for column in PREDICTORS:
            metrics.append({"scenario": name, "feature": column,
                            "ks_distance": ks_distance(reference[column].to_numpy(), frame[column].to_numpy()),
                            "reference_mean": float(reference[column].mean()),
                            "scenario_mean": float(frame[column].mean())})
    write_csv(pd.DataFrame(metrics), output / "drift_metrics.csv", artifacts)
    after = sha256_file(source_path)
    if before != after:
        raise RuntimeError("Source CSV changed during generation")
    relative_artifacts = {str(Path(path).relative_to(output)).replace("\\", "/"): value
                          for path, value in artifacts.items()}
    source_roles = {}
    for role in ["generation", "reference", "holdout"]:
        mask = partitions["partition"].eq(role)
        source_roles[role] = {
            "rows": int(mask.sum()), "fraud_count": int(source.loc[mask, "Class"].sum()),
            "predictor_groups": int(partitions.loc[mask, "predictor_group"].nunique()),
        }
    manifest = {
        "dataset_version": "1.0", "seed": args.seed, "columns": COLUMNS,
        "predictors": PREDICTORS, "target": "Class", "synthetic_rows": len(master),
        "source": {"path": str(source_path), "sha256": before, "sha256_after": after,
                   "rows": len(source), "fraud_count": int(source["Class"].sum()),
                   "duplicate_rows": int(source.duplicated().sum()),
                   "duplicate_predictor_rows": int(partitions["predictor_group"].duplicated().sum()),
                   "missing_cells": int(source.isna().sum().sum()), "unchanged": before == after},
        "source_partitions": source_roles,
        "partition_method": "Seeded Class-stratified predictor-group split, approximately 60/20/20; duplicate groups never split",
        "predictor_group_method": "pandas.util.hash_pandas_object(source[predictors], index=False), 16-digit hex",
        "csv_options": {"index": False, "float_format": "%.17g", "lineterminator": "LF", "reader_float_precision": "round_trip"},
        "runtime": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__},
        "scenario_settings": [
            {"name": name, "rows": len(datasets[name]),
             "fraud_count": int(datasets[name]["Class"].sum()),
             "fraud_rate": float(datasets[name]["Class"].mean()),
             "expected_feature_drift": name in ["mild_feature_drift", "strong_feature_drift", "gradual_drift"],
             "expected_fraud_rate_drift": name == "fraud_rate_drift"}
            for name in SCENARIOS
        ],
        "generation_parameters": parameters,
        "thresholds": {"drift_ks": 0.05, "rate_abs": 0.003},
        "reproducibility": {"all_scenario_frames_rebuilt_exactly": True, "metadata_rebuilt_exactly": True},
        "ci_fixtures": {"valid_rows": 1000, "valid_fraud_count": 50, "deliberately_enriched": True,
                        "expected_failures": {"invalid_missing_column": "missing V14",
                                              "invalid_null": "null V1", "invalid_label": "Class=2",
                                              "invalid_amount": "Amount=-1"}},
        "limitations": [
            "Synthetic stress-test corpus; do not randomly split this mixed scenario master for model performance claims.",
            "Paired scenarios intentionally share parents and baseline noise.",
            "Class labels are inherited assumptions after feature perturbation, not observed new fraud labels.",
            "Feature shifts and fraud-rate resampling do not establish realistic concept drift.",
            "Fraud-rate resampling can change feature marginals as well as the target distribution.",
            "Only generation-pool rows fit perturbation and drift parameters; reference and holdout are excluded.",
            "The original notebook previously used the full source. Exported holdout is untouched by this generator, not necessarily unseen by previously fitted models.",
            "Frozen holdout must be excluded from fitting/retraining when integrating this dataset with a fresh model pipeline.",
            "KS distance thresholds are demonstration effect-size gates, not p-value significance tests.",
            "Natural-rate batches contain few frauds and cannot support precise fraud-recall assertions.",
        ],
        "artifacts": relative_artifacts,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Created {len(master):,} synthetic rows; source hash unchanged; deterministic rebuild passed.", flush=True)
    print(f"Output: {output}", flush=True)


if __name__ == "__main__":
    main()
