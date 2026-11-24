"""Start the local tracking server or verify its Stage 1 smoke run over HTTP."""

import argparse
import hashlib
import json
import os
import re
import tomllib
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile, mkdtemp
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener


PROJECT_ROOT = Path(__file__).resolve().parents[1]
HOST = "127.0.0.1"
EXPERIMENT_NAME = "foundation-smoke"
ARTIFACT_NAME = "stage1_smoke.json"
ARTIFACT_BYTES = b'{"check":"mlflow_tracking","stage":1,"synthetic_fixture":true}\n'


def workspace_path(value):
    path = (PROJECT_ROOT / value).resolve()
    if not path.is_relative_to(PROJECT_ROOT):
        raise ValueError(f"Path {value!r} must be inside the project")
    return path


def configure_environment(state_dir):
    temp_dir = state_dir / "tmp"
    temp_dir.mkdir(parents=True, exist_ok=True)
    for name in ("TMPDIR", "TEMP", "TMP"):
        os.environ[name] = str(temp_dir)
    os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"


def serve(port, state_dir, host=HOST):
    from mlflow.cli import cli

    artifacts = state_dir / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    database_uri = f"sqlite:///{(state_dir / 'tracking.db').as_posix()}"
    os.environ.setdefault("MLFLOW_SERVER_ENABLE_JOB_EXECUTION", "false")
    cli.main(
        [
            "server",
            "--host", host,
            "--port", str(port),
            "--workers", "1",
            "--backend-store-uri", database_uri,
            "--serve-artifacts",
            "--artifacts-destination", artifacts.as_uri(),
        ],
        prog_name="mlflow",
    )


def get_server_version(tracking_uri):
    opener = build_opener(ProxyHandler({}))
    try:
        with opener.open(f"{tracking_uri}/health", timeout=5) as response:
            if response.read().strip() != b"OK":
                raise RuntimeError("Unexpected MLflow health response")
        with opener.open(f"{tracking_uri}/version", timeout=5) as response:
            return response.read().decode("utf-8").strip()
    except URLError as exc:
        raise RuntimeError(f"Cannot reach MLflow at {tracking_uri} ({exc.reason})") from exc


def log_smoke_run(client, experiment_id, state_dir):
    run = client.create_run(
        experiment_id,
        run_name="stage1-connectivity",
        tags={"run_kind": "smoke", "project_stage": "1"},
    )
    run_id = run.info.run_id
    try:
        fixture_dir = state_dir / "smoke_runs" / run_id
        fixture_dir.mkdir(parents=True, exist_ok=True)
        fixture = fixture_dir / ARTIFACT_NAME
        fixture.write_bytes(ARTIFACT_BYTES)
        client.log_param(run_id, "stage", "foundation", synchronous=True)
        client.log_metric(run_id, "connectivity", 1.0, synchronous=True)
        client.log_artifact(run_id, str(fixture))
    except Exception:
        client.set_terminated(run_id, "FAILED")
        raise
    client.set_terminated(run_id, "FINISHED")
    return run_id


def verify_smoke_run(client, run_id, state_dir):
    if re.fullmatch(r"[0-9a-f]{32}", run_id) is None:
        raise ValueError("Expected a 32-character hexadecimal MLflow run ID")
    run = client.get_run(run_id)
    experiment = client.get_experiment(run.info.experiment_id)
    if (
        experiment.name != EXPERIMENT_NAME
        or run.info.status != "FINISHED"
        or not run.info.artifact_uri.startswith("mlflow-artifacts:/")
        or run.data.tags.get("run_kind") != "smoke"
        or run.data.tags.get("project_stage") != "1"
        or run.data.params.get("stage") != "foundation"
        or run.data.metrics.get("connectivity") != 1.0
    ):
        raise RuntimeError(f"Unexpected stored metadata in smoke run {run_id}")

    download_dir = Path(mkdtemp(prefix=f"verify-{run_id}-", dir=state_dir / "tmp"))
    downloaded_file = Path(client.download_artifacts(run_id, ARTIFACT_NAME, str(download_dir)))
    downloaded_content = downloaded_file.read_bytes()
    if downloaded_content != ARTIFACT_BYTES:
        raise RuntimeError(f"Unexpected artifact content in smoke run {run_id}")
    return run, hashlib.sha256(downloaded_content).hexdigest()


def smoke(port, state_dir, report_path, existing_run_id):
    tracking_uri = f"http://{HOST}:{port}"
    server_version = get_server_version(tracking_uri)
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "10")
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")
    os.environ["MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT"] = "true"
    os.environ["MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR"] = "false"

    import mlflow
    from mlflow.tracking import MlflowClient

    if server_version != mlflow.__version__:
        raise RuntimeError(
            f"Tracking server version {server_version!r} differs from client {mlflow.__version__!r}"
        )
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)
    run_id = existing_run_id
    if run_id is None:
        experiment = mlflow.set_experiment(EXPERIMENT_NAME)
        run_id = log_smoke_run(client, experiment.experiment_id, state_dir)
    run, artifact_sha256 = verify_smoke_run(client, run_id, state_dir)

    report = {
        "status": "passed",
        "verified_at": datetime.now(timezone.utc).isoformat(),
        "verification": "existing_run" if existing_run_id else "new_run",
        "tracking_uri": tracking_uri,
        "mlflow_version": server_version,
        "experiment": EXPERIMENT_NAME,
        "run_id": run_id,
        "run_url": f"{tracking_uri}/#/experiments/{run.info.experiment_id}/runs/{run_id}",
        "params": run.data.params,
        "metrics": run.data.metrics,
        "artifact_uri": f"{run.info.artifact_uri}/{ARTIFACT_NAME}",
        "artifact_sha256": artifact_sha256,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="\n", dir=report_path.parent, delete=False
    ) as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    Path(handle.name).replace(report_path)
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    server_parser = commands.add_parser("server", help="start the persistent tracking server")
    server_parser.add_argument("--host", choices=(HOST, "0.0.0.0"), default=HOST)
    smoke_parser = commands.add_parser("smoke", help="verify a run and artifact over HTTP")
    smoke_parser.add_argument("--run-id", help="verify an existing smoke run after a restart")
    for command in commands.choices.values():
        command.add_argument("--port", type=int, help="override the configured local port")
    args = parser.parse_args()

    with (PROJECT_ROOT / "configs" / "foundation.toml").open("rb") as handle:
        config = tomllib.load(handle)["mlflow"]
    port = config["port"] if args.port is None else args.port
    if type(port) is not int or not 1 <= port <= 65535:
        parser.error("port must be between 1 and 65535")
    state_dir = workspace_path(config["state_dir"])
    configure_environment(state_dir)

    if args.command == "server":
        serve(port, state_dir, args.host)
    else:
        smoke(port, state_dir, workspace_path(config["report_path"]), args.run_id)


if __name__ == "__main__":
    main()
