"""Deploy or roll back a local Compose image and model pair."""

import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from time import monotonic, sleep
from urllib.request import ProxyHandler, build_opener
from uuid import uuid4


ROOT = Path(__file__).resolve().parents[1]
APP_SERVICES = ("api", "mlflow", "scorer", "monitor")


def output(*command, env=None):
    return subprocess.check_output(command, cwd=ROOT, env=env, text=True).strip()


def image_id(image):
    return output("docker", "image", "inspect", image, "--format", "{{.Id}}")


def model_pair(image, release):
    release = (ROOT / release).resolve()
    if release.parent != ROOT / "artifacts/releases":
        raise ValueError("Choose a version directory inside artifacts/releases")
    metadata = json.loads((release / "model_metadata.json").read_text(encoding="utf-8"))
    with (release / "model.pkl").open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    return {
        "image": image, "image_id": image_id(image), "release_dir": release.relative_to(ROOT).as_posix(),
        "model_version": metadata["model_version"], "model_sha256": digest, "threshold": metadata["threshold"],
    }


def wait_for_kafka(args, state_dir):
    env = dict(os.environ, STACK_STATE=str(state_dir), KAFKA_PORT=str(args.kafka_port))
    compose = ["docker", "compose", "-p", args.project]
    subprocess.run([*compose, "up", "-d", "--no-build", "--pull", "never", "kafka"], cwd=ROOT, env=env, check=True)
    container = output(*compose, "ps", "--all", "--quiet", "kafka", env=env)
    print("Waiting for Kafka to open its saved logs and accept requests.", flush=True)
    deadline = monotonic() + 600
    while True:
        status, health = output("docker", "inspect", "--format", "{{.State.Status}} {{.State.Health.Status}}", container).split()
        if status == "running" and health == "healthy":
            return
        if status != "running" or monotonic() >= deadline:
            raise RuntimeError(f"Kafka did not become ready ({status}, {health}). Inspect its Compose logs.")
        sleep(5)


def start_pair(args, state_dir, pair):
    if model_pair(pair["image"], Path(pair["release_dir"])) != pair:
        raise ValueError("The recorded image or model has changed")
    serving = state_dir / "descriptors" / f"{pair['model_sha256']}.toml"
    serving.parent.mkdir(parents=True, exist_ok=True)
    serving.write_text(
        "[serving]\n"
        f"release_dir = {json.dumps(pair['release_dir'])}\n"
        f"model_version = {json.dumps(pair['model_version'])}\n"
        f"model_sha256 = {json.dumps(pair['model_sha256'])}\n"
        'max_batch_size = 1000\nmonitoring_snapshot = ".runtime/monitoring/latest.json"\n',
        encoding="utf-8",
    )
    env = dict(os.environ, APP_IMAGE=pair["image"], STACK_STATE=str(state_dir), SERVING_CONFIG=str(serving),
               API_PORT=str(args.api_port), MLFLOW_PORT=str(args.mlflow_port), KAFKA_PORT=str(args.kafka_port))
    compose = ["docker", "compose", "-p", args.project]
    subprocess.run([*compose, "up", "-d", "--wait", "--wait-timeout", "240", "--no-build", "--pull", "never"], cwd=ROOT, env=env, check=True)
    for service in APP_SERVICES:
        container = output(*compose, "ps", "-q", service, env=env)
        if output("docker", "inspect", "--format", "{{.Image}}", container) != pair["image_id"]:
            raise RuntimeError(f"{service} is running a different image")
    api = f"http://127.0.0.1:{args.api_port}"
    opener = build_opener(ProxyHandler({}))
    with opener.open(api + "/model-info", timeout=10) as response:
        model = json.load(response)
    if (model["model_version"], model["threshold"]) != (pair["model_version"], pair["threshold"]):
        raise RuntimeError("The running API did not load the selected model")
    subprocess.run([
        sys.executable, "-B", "-m", "tests.kafka_integration", "--quick", "--api-url", api,
        "--bootstrap-servers", f"127.0.0.1:{args.kafka_port}", "--compose-project", args.project,
    ], cwd=ROOT, env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("deploy", "rollback"))
    parser.add_argument("--image")
    parser.add_argument("--release", type=Path)
    parser.add_argument("--project", default="fraud-stage6")
    parser.add_argument("--api-port", type=int, default=8100)
    parser.add_argument("--mlflow-port", type=int, default=5100)
    parser.add_argument("--kafka-port", type=int, default=9094)
    args = parser.parse_args()
    if re.fullmatch(r"[a-z0-9][a-z0-9_-]*", args.project) is None:
        parser.error("Use a lowercase Compose project name")
    ports = {name: getattr(args, f"{name}_port") for name in ("api", "mlflow", "kafka")}
    if len(set(ports.values())) != 3 or any(not 1 <= port <= 65535 for port in ports.values()):
        parser.error("Choose three distinct local ports")
    state_dir = ROOT / ".runtime/deployments" / args.project
    state = state_dir / "release.json"
    previous = json.loads(state.read_text(encoding="utf-8")) if state.exists() else {}
    current = previous.get("current")
    if current and previous["ports"] != ports:
        parser.error("Use the same ports as the recorded deployment")
    if args.action == "deploy":
        if args.image is None or args.release is None:
            parser.error("deploy requires --image and --release")
        target = model_pair(args.image, args.release)
    else:
        target = previous.get("previous")
        if target is None:
            parser.error("No previous image and model pair is recorded for this project")
    wait_for_kafka(args, state_dir)
    try:
        start_pair(args, state_dir, target)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError):
        if current is not None and current != target:
            start_pair(args, state_dir, current)
        raise
    result = {"status": "passed", "action": args.action, "ports": ports, "current": target,
              "previous": previous.get("previous") if target == current else current}
    staged = state.with_name(f".release-{uuid4().hex}.json")
    staged.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    staged.replace(state)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
