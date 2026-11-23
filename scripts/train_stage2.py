"""Run the two bounded real-data experiments and export the frozen winner."""

import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
from time import perf_counter
import tomllib
from uuid import uuid4


ROOT = Path(__file__).resolve().parents[1]
STAGE_CONFIG = ROOT / "configs/stage2.toml"
REPORTS = ROOT / "reports/stage2"
RELEASES = ROOT / "artifacts/releases"
LOCK = ROOT / "uv.lock"
ENVIRONMENT_PACKAGES = ("mlflow", "numpy", "pandas", "scikit-learn", "scipy", "threadpoolctl")


def read_toml(path):
    with path.open("rb") as stream:
        return tomllib.load(stream)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_once(path, data):
    content = json.dumps(data, indent=2, allow_nan=False) + "\n"
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(content)


def relative(path):
    return path.relative_to(ROOT).as_posix()


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def setup_mlflow_environment(temp_dir):
    temp_dir.mkdir(parents=True, exist_ok=True)
    os.environ.update({
        "TMPDIR": str(temp_dir), "TMP": str(temp_dir), "TEMP": str(temp_dir),
        "MLFLOW_DISABLE_TELEMETRY": "true",
        "MLFLOW_DISABLE_AGENT_HINT": "true",
        "MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT": "true",
        "MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR": "false",
        "MLFLOW_HTTP_REQUEST_TIMEOUT": "30",
        "MLFLOW_HTTP_REQUEST_MAX_RETRIES": "1",
    })


def fit_worker(args):
    import numpy as np
    import pandas as pd
    from threadpoolctl import threadpool_limits

    from fraud_detection.modeling import build_pipeline
    from fraud_detection.schema import FEATURE_COLUMNS, validate_features

    with np.load(args.training, allow_pickle=False) as data:
        features = pd.DataFrame(data["features"], columns=list(FEATURE_COLUMNS))
        labels = data["labels"]
    validate_features(features)
    pipeline = build_pipeline(args.algorithm, args.seed, logistic_c=args.logistic_c)
    with threadpool_limits(limits=args.cpu_threads):
        start = perf_counter()
        pipeline.fit(features, labels)
        fit_seconds = perf_counter() - start
    with args.pipeline.open("xb") as stream:
        pickle.dump(pipeline, stream, protocol=pickle.HIGHEST_PROTOCOL)
    write_once(args.pipeline.with_suffix(".fit.json"), {"fit_seconds": fit_seconds})


def flattened_numbers(prefix, values):
    return {f"{prefix}_{key}": value for key, value in values.items() if value is not None}


def run_candidate(mlflow, config, development, work, training, algorithm, name, logistic_c, remaining, lineage):
    from fraud_detection.data import file_sha256
    from fraud_detection.modeling import benchmark_latency, build_pipeline, choose_threshold, evaluate_scores, fraud_scores

    experiment = config["experiment"]
    gates = config["selection"]
    timeout = min(experiment["fit_timeout_seconds"], remaining)
    pipeline = work / f"{name}.pkl"
    steps = build_pipeline(algorithm, experiment["seed"], logistic_c=logistic_c).named_steps
    params = {f"classifier_{key}": value for key, value in steps["classifier"].get_params().items()}
    params.update({
        "algorithm": algorithm, "seed": experiment["seed"], "cpu_threads": experiment["cpu_threads"],
        "preprocessing": type(steps["preprocessing"]).__name__ if algorithm == "logistic_regression" else "passthrough",
        "fit_timeout_seconds": timeout, **gates,
    })
    params.update({key: value for key, value in development.identity.items() if isinstance(value, (str, int, float))})
    print(f"Fitting {name} with a {timeout:.0f}s cap", flush=True)

    with mlflow.start_run(run_name=name, tags={"run_kind": "model_selection", "dataset_type": "real"}) as run:
        result = {"name": name, "algorithm": algorithm, "run_id": run.info.run_id, "parameters": params}
        mlflow.log_params(params)
        mlflow.log_dict(config, "stage2_config.json")
        mlflow.log_dict(lineage, "data_identity.json")
        command = [
            sys.executable, "-B", str(Path(__file__).resolve()), "_fit", str(training), str(pipeline), algorithm,
            str(experiment["seed"]), str(logistic_c), str(experiment["cpu_threads"]),
        ]
        worker_log = work / f"{name}.log"
        start = perf_counter()
        try:
            with worker_log.open("xb") as log:
                subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, timeout=timeout, check=True)
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
            elapsed = perf_counter() - start
            status = "timeout" if isinstance(exc, subprocess.TimeoutExpired) else "failed"
            result.update(status=status, fit_worker_seconds=elapsed, eligible=False, worker_log=relative(worker_log))
            mlflow.set_tag("fit_status", status)
            mlflow.log_metric("fit_worker_seconds", elapsed)
            mlflow.log_artifact(str(worker_log))
            mlflow.log_dict(result, "candidate.json")
            mlflow.end_run(status="KILLED" if status == "timeout" else "FAILED")
            print(f"{name}: {status}", flush=True)
            return result

        elapsed = perf_counter() - start
        with pipeline.open("rb") as stream:
            fitted = pickle.load(stream)
        scores = fraud_scores(fitted, development.X_val)
        threshold = choose_threshold(
            development.y_val, scores, min_recall=gates["min_recall"], min_precision=gates["min_precision"]
        )
        # Keep discrimination and an explicitly labeled 0.5 diagnostic if there is no eligible threshold.
        metrics = evaluate_scores(development.y_val, scores, 0.5 if threshold is None else threshold)
        latency = benchmark_latency(fitted, development.X_val, **config["benchmark"])
        fit_seconds = read_json(pipeline.with_suffix(".fit.json"))["fit_seconds"]
        result.update(
            status="completed", fit_seconds=fit_seconds, fit_worker_seconds=elapsed,
            pipeline_path=relative(pipeline), pipeline_sha256=file_sha256(pipeline), pipeline_bytes=pipeline.stat().st_size,
            threshold=threshold, validation=metrics, latency=latency,
            eligible=threshold is not None and latency["p95_ms"] <= gates["max_pipeline_p95_ms"],
        )
        mlflow.log_metrics({
            **flattened_numbers("validation", metrics), **flattened_numbers("latency", latency),
            "fit_seconds": fit_seconds, "fit_worker_seconds": elapsed, "pipeline_bytes": result["pipeline_bytes"],
        })
        mlflow.set_tags({"fit_status": "completed", "eligible": str(result["eligible"]).lower()})
        mlflow.log_dict(result, "candidate.json")
        print(f"{name}: AP {metrics['average_precision']:.4f}, p95 {latency['p95_ms']:.3f} ms", flush=True)
        return result


def fit_and_choose(mlflow, config, development, work, lineage):
    import numpy as np

    training = work / "training.npz"
    with training.open("xb") as stream:
        np.savez(stream, features=development.X_train.to_numpy(), labels=development.y_train.to_numpy())
    candidates = []
    remaining = config["experiment"]["total_fit_seconds"]
    for algorithm, name, logistic_c in (
        ("logistic_regression", "logistic_regression", 1.0),
        ("random_forest", "random_forest", 1.0),
        ("logistic_regression", "logistic_regression_fallback", 0.1),
    ):
        if remaining <= 0 or (name.endswith("_fallback") and all(row["status"] == "completed" for row in candidates)):
            break
        result = run_candidate(mlflow, config, development, work, training, algorithm, name, logistic_c, remaining, lineage)
        candidates.append(result)
        remaining -= result["fit_worker_seconds"]

    qualified = [candidate for candidate in candidates if candidate["eligible"]]
    if not qualified:
        write_once(work / "candidates.json", candidates)
        raise RuntimeError(f"No candidate met the predefined selection gates; see {relative(work)} and MLflow")
    best_ap = max(candidate["validation"]["average_precision"] for candidate in qualified)
    margin = config["selection"]["average_precision_near_tie"]
    near_best = [candidate for candidate in qualified if best_ap - candidate["validation"]["average_precision"] <= margin]
    winner = min(near_best, key=lambda candidate: (candidate["latency"]["p95_ms"], candidate["pipeline_bytes"]))
    return candidates, winner


def evaluate_frozen_holdout(selection, development, pipeline):
    from fraud_detection.modeling import evaluate_scores, fraud_scores
    from fraud_detection.training_data import load_holdout

    path = REPORTS / "holdout.json"
    winner = selection["winner"]
    identity = {
        "run_id": winner["run_id"], "pipeline_sha256": winner["pipeline_sha256"],
        "threshold": winner["threshold"], "holdout_sha256": development.identity["holdout_sha256"],
    }
    if path.exists():
        record = read_json(path)
        if record["identity"] != identity:
            raise RuntimeError("Saved holdout metrics belong to a different frozen selection")
        return record
    claim = ROOT / selection["workspace"] / "holdout_started.json"
    if claim.exists():
        raise RuntimeError("A prior holdout evaluation started without recorded metrics; inspect its saved evidence")
    write_once(claim, {"started_at": utc_now(), **identity})
    features, labels = load_holdout(ROOT, development.identity)
    metrics = evaluate_scores(labels, fraud_scores(pipeline, features), winner["threshold"])
    gates = selection["config"]["selection"]
    quality_passed = metrics["precision"] is not None and metrics["precision"] >= gates["min_precision"] and metrics["recall"] >= gates["min_recall"]
    record = {"identity": identity, "evaluated_at": utc_now(), "metrics": metrics, "demo_quality_gates_met": quality_passed}
    write_once(path, record)
    return record


def export_and_check(mlflow, tracking_uri, experiment_id, selection, pipeline, development, holdout, work):
    from fraud_detection.artifacts import export_bundle, verify_bundle_in_subprocess
    from fraud_detection.data import file_sha256

    winner = selection["winner"]
    run_id = winner["run_id"]
    model_version = selection["model_version"]
    release_dir = RELEASES / model_version
    metadata = {
        "model_version": model_version, "mlflow_run_id": run_id, "mlflow_experiment_id": str(experiment_id),
        "algorithm": winner["algorithm"], "data_identity": development.identity,
        "fitted_pipeline_sha256": winner["pipeline_sha256"], "selection_config": selection["config"],
        "mlflow_uri": tracking_uri, "fit_seconds": winner["fit_seconds"],
    }
    metrics = {"validation": winner["validation"], "latency": winner["latency"], "holdout": holdout["metrics"],
               "holdout_demo_quality_gates_met": holdout["demo_quality_gates_met"]}
    export_dir = release_dir
    if not export_dir.exists():
        import pandas as pd

        parity_count = selection["config"]["release"]["parity_rows"]
        fraud = development.X_val.loc[development.y_val.eq(1)].head(parity_count // 2)
        legitimate = development.X_val.loc[development.y_val.eq(0)].head(parity_count - len(fraud))
        parity = pd.concat([fraud, legitimate])
        export_dir = RELEASES / ".staging" / uuid4().hex / model_version
        export_bundle(export_dir, pipeline, winner["threshold"], metadata, metrics, parity, LOCK)
    bundle_metadata = read_json(export_dir / "model_metadata.json")
    if any(bundle_metadata[key] != value for key, value in metadata.items()) or bundle_metadata["threshold"] != winner["threshold"]:
        raise RuntimeError("The release metadata does not match the frozen selection")
    if read_json(export_dir / "metrics.json") != metrics:
        raise RuntimeError("The release metrics do not match the frozen validation and holdout results")
    parity_result = verify_bundle_in_subprocess(export_dir)
    if export_dir != release_dir:
        export_dir.rename(release_dir)
    artifact = release_dir / "model.pkl"
    digest = file_sha256(artifact)
    mlflow_client = mlflow.tracking.MlflowClient()
    with mlflow.start_run(run_id=run_id):
        mlflow.log_metrics(flattened_numbers("holdout", holdout["metrics"]))
        mlflow.set_tags({
            "selection_status": "selected", "holdout_demo_quality_gates_met": str(holdout["demo_quality_gates_met"]).lower(),
            "model_version": model_version, "model_sha256": digest,
        })
        mlflow.log_artifact(str(REPORTS / "holdout.json"))
        mlflow.log_dict(parity_result, "fresh_process_parity.json")
        mlflow.log_artifacts(str(release_dir), artifact_path="release")
    verification_dir = work / f"mlflow-download-{uuid4().hex}"
    verification_dir.mkdir()
    downloaded = mlflow_client.download_artifacts(run_id, "release/model.pkl", str(verification_dir))
    if file_sha256(Path(downloaded)) != digest or mlflow_client.get_run(run_id).data.tags["model_version"] != model_version:
        raise RuntimeError("The MLflow model artifact does not match the verified release")
    return {"directory": relative(release_dir), "model_pkl": relative(artifact), "model_sha256": digest,
            "model_bytes": artifact.stat().st_size, "fresh_process_parity": parity_result, "mlflow_artifact_verified": True}


def train():
    report = REPORTS / "training.json"
    if report.exists():
        print(f"Stage 2 evidence already recorded in {relative(report)}")
        return
    config = read_toml(STAGE_CONFIG)
    experiment = config["experiment"]
    if not (0 < experiment["fit_timeout_seconds"] <= 300 and 0 < experiment["total_fit_seconds"] <= 900):
        raise ValueError("Fit limits must be within five minutes per fit and fifteen minutes total")
    if experiment["cpu_threads"] != 1:
        raise ValueError("Stage 2 comparisons use one CPU thread")
    REPORTS.mkdir(parents=True, exist_ok=True)
    RELEASES.mkdir(parents=True, exist_ok=True)
    selection_path = REPORTS / "selection.json"
    selection = read_json(selection_path) if selection_path.exists() else None
    work = (ROOT / selection["workspace"]) if selection else ROOT / ".runtime/stage2" / uuid4().hex
    setup_mlflow_environment(work / "tmp")

    import mlflow
    from threadpoolctl import threadpool_limits

    from fraud_detection.data import file_sha256
    from fraud_detection.training_data import load_development

    port = read_toml(ROOT / "configs/foundation.toml")["mlflow"]["port"]
    tracking_uri = f"http://127.0.0.1:{port}"
    mlflow.set_tracking_uri(tracking_uri)
    tracking_experiment = mlflow.set_experiment(experiment["name"])
    print("Loading and validating the frozen real development split", flush=True)
    development = load_development(ROOT)
    lineage = {"data": development.identity, "environment": {name: version(name) for name in ENVIRONMENT_PACKAGES},
               "python": sys.version.split()[0], "lock_sha256": file_sha256(LOCK)}

    with threadpool_limits(limits=experiment["cpu_threads"]):
        if selection is None:
            candidates, winner = fit_and_choose(mlflow, config, development, work, lineage)
            selection = {"frozen_at": utc_now(), "workspace": relative(work), "config": config, "lineage": lineage,
                         "model_version": f"stage2-{winner['run_id'][:12]}", "winner": winner, "candidates": candidates}
            write_once(selection_path, selection)
        elif selection["config"] != config or selection["lineage"] != lineage:
            raise RuntimeError("The configuration or data identity differs from the frozen selection")
        winner = selection["winner"]
        fitted_path = ROOT / winner["pipeline_path"]
        if file_sha256(fitted_path) != winner["pipeline_sha256"]:
            raise RuntimeError("The fitted pipeline differs from the frozen selection")
        with fitted_path.open("rb") as stream:
            pipeline = pickle.load(stream)
        client = mlflow.tracking.MlflowClient()
        client.set_tag(winner["run_id"], "selection_status", "frozen_before_holdout")
        client.log_artifact(winner["run_id"], str(selection_path))
        print(f"Frozen {winner['name']} at threshold {winner['threshold']:.8f}", flush=True)
        holdout = evaluate_frozen_holdout(selection, development, pipeline)
        release = export_and_check(mlflow, tracking_uri, tracking_experiment.experiment_id, selection, pipeline, development, holdout, work)

    write_once(report, {"status": "passed", "completed_at": utc_now(), "mlflow_experiment_id": tracking_experiment.experiment_id,
                        "selection": selection, "holdout": holdout, "release": release})
    print(f"Stage 2 verified. Evidence: {relative(report)}", flush=True)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "_fit":
        parser = argparse.ArgumentParser()
        parser.add_argument("training", type=Path)
        parser.add_argument("pipeline", type=Path)
        parser.add_argument("algorithm")
        parser.add_argument("seed", type=int)
        parser.add_argument("logistic_c", type=float)
        parser.add_argument("cpu_threads", type=int)
        fit_worker(parser.parse_args(sys.argv[2:]))
    else:
        argparse.ArgumentParser(description=__doc__).parse_args()
        train()


if __name__ == "__main__":
    main()
