"""Independently validate the credit-card synthetic CSV dataset bundle.

This command reads data only. Supply --report to explicitly save a JSON report.
No generator code is imported, and no model is fitted or evaluated.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


COLUMNS = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount", "Class"]
PREDICTORS = COLUMNS[:-1]
SCENARIOS = [
    "baseline", "mild_feature_drift", "strong_feature_drift",
    "fraud_rate_drift", "gradual_drift",
]
EXPECTED_FRAUDS = dict(zip(SCENARIOS, [35, 35, 35, 200, 35]))
SHIFT_DIRECTIONS = {"V1": 1.0, "V4": 1.0, "V14": -1.0}
SELECTED = [*SHIFT_DIRECTIONS, "Amount"]


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, float_precision="round_trip")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def predictor_hashes(frame: pd.DataFrame) -> pd.Series:
    return pd.util.hash_pandas_object(frame[PREDICTORS], index=False)


def empirical_ks(reference: np.ndarray, current: np.ndarray) -> float:
    """Two-sample empirical KS distance, without a p-value or scipy dependency."""
    left = np.sort(np.asarray(reference, dtype=np.float64))
    right = np.sort(np.asarray(current, dtype=np.float64))
    if len(left) == 0 or len(right) == 0:
        raise ValueError("Cannot measure drift on an empty sample")
    points = np.sort(np.concatenate([left, right]))
    left_cdf = np.searchsorted(left, points, side="right") / len(left)
    right_cdf = np.searchsorted(right, points, side="right") / len(right)
    return float(np.max(np.abs(left_cdf - right_cdf)))


def data_issues(frame: pd.DataFrame) -> set[str]:
    """Validate inference/training CSV schema and basic value constraints."""
    issues: set[str] = set()
    if list(frame.columns) != COLUMNS:
        issues.add("schema")
    available = [column for column in COLUMNS if column in frame]
    if not available:
        return issues
    values = frame[available]
    if values.isna().any().any():
        issues.add("null")
    if not all(pd.api.types.is_numeric_dtype(values[c]) for c in available):
        issues.add("numeric")
    numeric = values.apply(pd.to_numeric, errors="coerce")
    if np.isinf(numeric.to_numpy(dtype=np.float64)).any():
        issues.add("nonfinite")
    if "Class" in numeric and not numeric["Class"].dropna().isin([0, 1]).all():
        issues.add("label")
    if "Amount" in numeric and (numeric["Amount"] < 0).any():
        issues.add("amount")
    if "Time" in numeric and (numeric["Time"] < 0).any():
        issues.add("time")
    return issues


class Validator:
    def __init__(self, dataset_dir: Path, source: Path | None):
        self.root = dataset_dir.resolve()
        self.source_override = source
        self.checks: list[dict] = []
        self.metrics: dict = {}

    def check(self, name: str, condition: bool, detail=None) -> bool:
        result = {"name": name, "passed": bool(condition)}
        if detail is not None:
            result["detail"] = detail
        self.checks.append(result)
        return bool(condition)

    def require(self, name: str, condition: bool, detail=None) -> None:
        if not self.check(name, condition, detail):
            raise ValueError(f"Required structure failed: {name}")

    def run(self) -> dict:
        try:
            self.validate()
        except Exception as exc:
            self.check("validation_completed", False, f"{type(exc).__name__}: {exc}")
        failures = [item for item in self.checks if not item["passed"]]
        return {
            "status": "passed" if not failures else "failed",
            "dataset_dir": str(self.root),
            "checks_passed": len(self.checks) - len(failures),
            "checks_failed": len(failures),
            "checks": self.checks,
            "metrics": self.metrics,
            "limitations": [
                "KS distances describe marginal distribution changes, not model quality.",
                "Inherited synthetic labels assume the configured feature perturbations preserve class.",
                "Synthetic records are dependent on source parents and are not independent real evidence.",
            ],
        }

    def validate(self) -> None:
        manifest = json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))
        self.require("manifest_columns", manifest.get("columns") == COLUMNS)
        self.check("manifest_seed", isinstance(manifest.get("seed"), int))
        settings = manifest.get("scenario_settings", [])
        settings_by_name = {setting["name"]: setting for setting in settings}
        self.require("manifest_scenarios", len(settings) == 5 and set(settings_by_name) == set(SCENARIOS))
        for name in SCENARIOS:
            setting = settings_by_name[name]
            self.check(f"manifest_{name}_size", setting.get("rows") == 20_000)
            self.check(f"manifest_{name}_frauds", setting.get("fraud_count") == EXPECTED_FRAUDS[name])
        thresholds = manifest.get("thresholds", {})
        ks_threshold = float(thresholds["drift_ks"])
        rate_threshold = float(thresholds["rate_abs"])
        self.check("ks_threshold", ks_threshold == 0.05)
        self.check("rate_threshold", rate_threshold == 0.003)
        for relative_path, artifact in manifest.get("artifacts", {}).items():
            artifact_path = (self.root / relative_path).resolve()
            self.require(f"artifact_within_bundle_{relative_path}", self.root in artifact_path.parents)
            self.require(f"artifact_exists_{relative_path}", artifact_path.is_file())
            self.check(f"artifact_hash_{relative_path}", sha256(artifact_path) == artifact["sha256"])
            self.check(f"artifact_bytes_{relative_path}", artifact_path.stat().st_size == artifact["bytes"])

        source_path = self.source_override or Path(manifest["source"]["path"])
        self.require("source_exists", source_path.is_file())
        self.check("source_sha256", sha256(source_path) == manifest["source"]["sha256"])
        source = read_csv(source_path)
        self.require("source_schema", list(source.columns) == COLUMNS)
        self.check("source_rows", len(source) == manifest["source"]["rows"])
        self.check("source_valid_values", not data_issues(source))
        source_fingerprints = predictor_hashes(source)

        partitions = read_csv(self.root / "source_partitions.csv")
        required_partition_columns = {"source_row_id", "predictor_group", "partition", "class_label"}
        self.require("partition_schema", required_partition_columns <= set(partitions.columns))
        self.require("partition_rows", len(partitions) == len(source))
        self.require("partition_complete_ids", np.array_equal(
            np.sort(partitions["source_row_id"].to_numpy()), np.arange(len(source))))
        partitions = partitions.sort_values("source_row_id").reset_index(drop=True)
        self.require("partition_roles", set(partitions["partition"]) == {"generation", "reference", "holdout"})
        expected_group_strings = source_fingerprints.map(lambda value: f"{int(value):016x}")
        self.check("predictor_groups_match_source", np.array_equal(
            partitions["predictor_group"].to_numpy(), expected_group_strings.to_numpy()))
        self.check("partition_class_labels", np.array_equal(
            partitions["class_label"].to_numpy(), source["Class"].to_numpy()))
        roles_per_group = partitions.assign(actual_group=source_fingerprints).groupby("actual_group")["partition"].nunique()
        self.check("source_duplicate_groups_disjoint", int(roles_per_group.max()) == 1)
        role_counts = partitions.groupby("partition").size().astype(int).to_dict()
        self.metrics["source_partition_rows"] = role_counts

        real_frames = {}
        for role in ["reference", "holdout"]:
            actual = read_csv(self.root / f"{role}.csv")
            expected = source.loc[partitions["partition"].eq(role)].reset_index(drop=True)
            self.require(f"{role}_schema", list(actual.columns) == COLUMNS)
            self.require(f"{role}_rows", len(actual) == len(expected))
            self.check(f"{role}_matches_source", np.allclose(
                actual.to_numpy(dtype=np.float64), expected.to_numpy(dtype=np.float64),
                rtol=1e-12, atol=1e-12))
            self.check(f"{role}_valid_values", not data_issues(actual))
            self.check(f"{role}_both_classes", set(actual["Class"]) == {0, 1})
            real_frames[role] = actual

        master = read_csv(self.root / "creditcard_synthetic_100000.csv")
        self.require("master_schema", list(master.columns) == COLUMNS)
        self.require("master_rows", len(master) == 100_000)
        self.check("master_valid_values", not data_issues(master))
        self.check("master_finite", bool(np.isfinite(master.to_numpy(dtype=np.float64)).all()))
        self.check("master_unique_rows", int(master.duplicated().sum()) == 0)

        metadata = read_csv(self.root / "synthetic_metadata.csv")
        metadata_columns = {
            "synthetic_row_id", "master_row_index", "scenario", "batch_id", "source_row_id",
            "source_partition", "is_synthetic", "drift_strength", "amount_multiplier",
        }
        self.require("metadata_schema", metadata_columns <= set(metadata.columns))
        self.require("metadata_rows", len(metadata) == len(master))
        self.check("metadata_indices", np.array_equal(metadata["master_row_index"], np.arange(len(master))))
        expected_ids = np.array([f"syn_{index + 1:08d}" for index in range(len(master))])
        self.check("metadata_unique_ids", np.array_equal(metadata["synthetic_row_id"], expected_ids))
        self.check("metadata_synthetic_flags", metadata["is_synthetic"].eq(1).all())
        self.check("metadata_generation_role", metadata["source_partition"].eq("generation").all())
        self.require("metadata_parent_ids", metadata["source_row_id"].isin(partitions["source_row_id"]).all())
        parent_ids = metadata["source_row_id"].to_numpy(dtype=np.int64)
        self.check("metadata_integer_parent_ids", np.array_equal(parent_ids, metadata["source_row_id"]))
        parent_roles = partitions.iloc[parent_ids]["partition"].to_numpy()
        self.check("all_parents_generation", bool((parent_roles == "generation").all()))
        self.check("synthetic_labels_match_parents", np.array_equal(
            master["Class"].to_numpy(), source.iloc[parent_ids]["Class"].to_numpy()))
        self.check("synthetic_times_match_parents", np.array_equal(
            master["Time"].to_numpy(), source.iloc[parent_ids]["Time"].to_numpy()))
        self.check("metadata_numeric_finite", bool(np.isfinite(
            metadata[["drift_strength", "amount_multiplier"]].to_numpy(dtype=np.float64)).all()))

        generated_hashes = predictor_hashes(master).to_numpy()
        for role, frame in real_frames.items():
            overlap_count = int(np.isin(generated_hashes, predictor_hashes(frame).to_numpy()).sum())
            self.check(f"generated_no_exact_{role}_predictor_overlap", overlap_count == 0, overlap_count)

        scenarios = {}
        scenario_metadata = {}
        self.metrics["scenarios"] = {}
        reference = real_frames["reference"]
        for index, name in enumerate(SCENARIOS):
            segment = master.iloc[index * 20_000:(index + 1) * 20_000].reset_index(drop=True)
            segment_metadata = metadata.iloc[index * 20_000:(index + 1) * 20_000].reset_index(drop=True)
            scenario = read_csv(self.root / "scenarios" / f"{name}.csv")
            self.require(f"{name}_schema", list(scenario.columns) == COLUMNS)
            self.require(f"{name}_rows", len(scenario) == 20_000)
            self.check(f"{name}_matches_master", scenario.equals(segment))
            self.check(f"{name}_metadata_scenario", segment_metadata["scenario"].eq(name).all())
            self.check(f"{name}_fraud_count", int(scenario["Class"].sum()) == EXPECTED_FRAUDS[name])
            if name != "gradual_drift":
                self.check(f"{name}_batch_ids", segment_metadata["batch_id"].eq(1).all())
            ks_values = {column: empirical_ks(reference[column].to_numpy(), scenario[column].to_numpy())
                         for column in PREDICTORS}
            self.metrics["scenarios"][name] = {
                "rows": len(scenario), "fraud_count": int(scenario["Class"].sum()),
                "fraud_rate": float(scenario["Class"].mean()), "ks_by_feature": ks_values,
                "max_ks": max(ks_values.values()),
                "selected_max_ks": max(ks_values[column] for column in SELECTED),
            }
            scenarios[name] = scenario
            scenario_metadata[name] = segment_metadata

        measured = self.metrics["scenarios"]
        self.check("baseline_below_drift_threshold", measured["baseline"]["max_ks"] < ks_threshold,
                   measured["baseline"]["max_ks"])
        self.check("mild_feature_drift_detected", measured["mild_feature_drift"]["selected_max_ks"] > ks_threshold,
                   measured["mild_feature_drift"]["selected_max_ks"])
        self.check("strong_drift_exceeds_mild", measured["strong_feature_drift"]["selected_max_ks"] >
                   measured["mild_feature_drift"]["selected_max_ks"])
        reference_rate = float(reference["Class"].mean())
        rate_difference = abs(measured["fraud_rate_drift"]["fraud_rate"] - reference_rate)
        self.metrics["reference_fraud_rate"] = reference_rate
        self.metrics["fraud_rate_absolute_difference"] = rate_difference
        self.check("fraud_rate_drift_detected", rate_difference > rate_threshold, rate_difference)

        baseline = scenarios["baseline"]
        for name in ["mild_feature_drift", "strong_feature_drift", "gradual_drift"]:
            self.check(f"{name}_paired_parent_ids", np.array_equal(
                scenario_metadata[name]["source_row_id"], scenario_metadata["baseline"]["source_row_id"]))
            self.check(f"{name}_paired_labels", np.array_equal(scenarios[name]["Class"], baseline["Class"]))
            self.check(f"{name}_time_unchanged", np.array_equal(scenarios[name]["Time"], baseline["Time"]))
            for column, direction in SHIFT_DIRECTIONS.items():
                deltas = direction * (scenarios[name][column].to_numpy() - baseline[column].to_numpy())
                self.check(f"{name}_{column}_shift_direction", bool((deltas >= -1e-12).all()) and
                           float((deltas > 1e-12).mean()) > 0.99)
            self.check(f"{name}_amount_shift_direction", bool(
                (scenarios[name]["Amount"].to_numpy() >= baseline["Amount"].to_numpy() - 1e-12).all()))
        for column, direction in SHIFT_DIRECTIONS.items():
            strong_vs_mild = direction * (scenarios["strong_feature_drift"][column].to_numpy() -
                                          scenarios["mild_feature_drift"][column].to_numpy())
            # A bounded perturbation can saturate at the source pool's edge.
            # Equal mild/strong values are legitimate only at that declared edge.
            edge_kind = "v_maximum" if direction > 0 else "v_minimum"
            edge = float(manifest["generation_parameters"][edge_kind][column])
            unchanged = strong_vs_mild <= 1e-12
            saturated = np.isclose(scenarios["mild_feature_drift"][column].to_numpy(),
                                   edge, rtol=1e-12, atol=1e-12)
            stronger_condition = (
                bool((strong_vs_mild >= -1e-12).all())
                and float(np.median(strong_vs_mild)) > 0
                and bool(saturated[unchanged].all())
            )
            self.check(f"strong_exceeds_mild_paired_{column}", stronger_condition, {
                "strictly_stronger_fraction": float((strong_vs_mild > 1e-12).mean()),
                "saturated_equal_rows": int(unchanged.sum()),
                "all_equal_rows_at_declared_bound": bool(saturated[unchanged].all()),
            })

        gradual_metadata = scenario_metadata["gradual_drift"]
        self.check("gradual_batch_order", np.array_equal(gradual_metadata["batch_id"], np.repeat(np.arange(1, 6), 4_000)))
        gradual_metrics = []
        robust_scales = (reference[list(SHIFT_DIRECTIONS)].quantile(0.75) -
                         reference[list(SHIFT_DIRECTIONS)].quantile(0.25)).replace(0, 1)
        for batch in range(1, 6):
            batch_slice = slice((batch - 1) * 4_000, batch * 4_000)
            batch_frame = scenarios["gradual_drift"].iloc[batch_slice]
            batch_base = baseline.iloc[batch_slice]
            batch_metadata = gradual_metadata.iloc[batch_slice]
            self.check(f"gradual_batch_{batch}_frauds", int(batch_frame["Class"].sum()) == 7)
            strengths = batch_metadata["drift_strength"].unique()
            self.check(f"gradual_batch_{batch}_constant_strength", len(strengths) == 1)
            normalized_shifts = []
            for column, direction in SHIFT_DIRECTIONS.items():
                normalized_shifts.append(float(np.median(direction * (
                    batch_frame[column].to_numpy() - batch_base[column].to_numpy())) / robust_scales[column]))
            ks_by_selected = {column: empirical_ks(reference[column].to_numpy(), batch_frame[column].to_numpy())
                              for column in SELECTED}
            gradual_metrics.append({
                "batch_id": batch, "strength": float(strengths[0]),
                "mean_normalized_paired_shift": float(np.mean(normalized_shifts)),
                "selected_max_ks": max(ks_by_selected.values()), "ks_by_selected_feature": ks_by_selected,
            })
        self.metrics["gradual_batches"] = gradual_metrics
        self.check("gradual_strengths_increase", bool(np.all(np.diff([m["strength"] for m in gradual_metrics]) > 0)))
        self.check("gradual_paired_shifts_increase", bool(np.all(np.diff(
            [m["mean_normalized_paired_shift"] for m in gradual_metrics]) > 0)))
        self.check("gradual_final_drift_detected", gradual_metrics[-1]["selected_max_ks"] > ks_threshold)

        fixture_expectations = {
            "valid.csv": set(), "invalid_missing_column.csv": {"schema"},
            "invalid_null.csv": {"null"}, "invalid_label.csv": {"label"},
            "invalid_amount.csv": {"amount"},
        }
        fixture_results = {}
        for filename, expected_issues in fixture_expectations.items():
            fixture = read_csv(self.root / "ci_fixtures" / filename)
            found = data_issues(fixture)
            self.check(f"fixture_{filename}_expected_result", found == expected_issues,
                       {"expected": sorted(expected_issues), "observed": sorted(found)})
            fixture_results[filename] = sorted(found)
            if filename == "valid.csv":
                self.check("valid_fixture_rows", len(fixture) == 1_000)
                self.check("valid_fixture_frauds", int(fixture["Class"].sum()) == 50)
        self.metrics["fixture_issues"] = fixture_results

        recorded_drift = read_csv(self.root / "drift_metrics.csv")
        self.require("drift_metrics_schema", {"scenario", "feature", "ks_distance"} <= set(recorded_drift.columns))
        self.check("drift_metrics_rows", len(recorded_drift) == len(SCENARIOS) * len(PREDICTORS))
        recorded_pairs = set(zip(recorded_drift["scenario"], recorded_drift["feature"]))
        expected_pairs = {(scenario, feature) for scenario in SCENARIOS for feature in PREDICTORS}
        self.require("drift_metrics_complete_pairs", recorded_pairs == expected_pairs)
        drift_matches = all(np.isclose(
            float(row.ks_distance), measured[row.scenario]["ks_by_feature"][row.feature],
            rtol=1e-12, atol=1e-12)
            for row in recorded_drift.itertuples())
        self.check("drift_metrics_independent_recalculation", drift_matches)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--source", type=Path, help="Override the source path recorded in manifest.json")
    parser.add_argument("--report", type=Path, help="Write the complete validation report to this path")
    args = parser.parse_args()
    report = Validator(args.dataset_dir, args.source).run()
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    summary = {key: report[key] for key in ["status", "dataset_dir", "checks_passed", "checks_failed"]}
    summary["failed_checks"] = [check for check in report["checks"] if not check["passed"]]
    summary["scenario_metrics"] = {
        name: {key: value for key, value in values.items() if key != "ks_by_feature"}
        for name, values in report["metrics"].get("scenarios", {}).items()
    }
    print(json.dumps(summary, indent=2, allow_nan=False))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
