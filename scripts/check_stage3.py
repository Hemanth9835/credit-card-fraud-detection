"""Check the live Stage 3 API against the selected release's parity fixture."""

from argparse import ArgumentParser
from datetime import datetime, timezone
from hashlib import file_digest
from html.parser import HTMLParser
import json
from math import isclose
from pathlib import Path
from statistics import median, quantiles
import sys
from time import perf_counter
import tomllib
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener


ROOT = Path(__file__).resolve().parents[1]
SCORE_TOLERANCE = 1e-12


class CheckFailure(RuntimeError):
    pass


class UploadPage(HTMLParser):
    has_file_input = False

    def handle_starttag(self, tag, attrs):
        if tag == "input" and dict(attrs).get("type", "").lower() == "file":
            self.has_file_input = True


def project_path(path):
    resolved = (ROOT / path).resolve()
    if ROOT not in resolved.parents:
        raise CheckFailure("Expected a path inside the project folder")
    return resolved


def local_base_url(value):
    parts = urlsplit(value)
    if (
        parts.scheme != "http" or parts.hostname not in {"localhost", "127.0.0.1", "::1"}
        or parts.username is not None or parts.password is not None
        or parts.path not in {"", "/"} or parts.query or parts.fragment
    ):
        raise CheckFailure("Use a loopback HTTP base URL for the local API")
    return value.rstrip("/")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def selected_release():
    with (ROOT / "configs/stage3.toml").open("rb") as config_file:
        settings = tomllib.load(config_file)["serving"]
    report = read_json(ROOT / "reports/stage2/training.json")
    release = project_path(settings["release_dir"])
    if report["status"] != "passed" or release != project_path(report["release"]["directory"]):
        raise CheckFailure("The configured release differs from the verified Stage 2 release")
    with (release / "model.pkl").open("rb") as model_file:
        digest = file_digest(model_file, "sha256").hexdigest()
    if digest != settings["model_sha256"] or digest != report["release"]["model_sha256"]:
        raise CheckFailure("The configured model checksum differs from the verified release")
    metadata = read_json(release / "model_metadata.json")
    if settings["model_version"] != metadata["model_version"]:
        raise CheckFailure("The configured model version differs from the release metadata")
    return settings, metadata, read_json(release / "parity_fixture.json")


def require(condition, message):
    if not condition:
        raise CheckFailure(message)


def check_api(base_url):
    settings, metadata, fixture = selected_release()
    opener = build_opener(ProxyHandler({}))
    checks = []
    errors = []
    score_differences = []

    def request(path, *, payload=None, expected_status=200, as_json=True):
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if body is not None else {}
        try:
            response = opener.open(Request(base_url + path, data=body, headers=headers), timeout=15)
        except HTTPError as error:
            response = error
        with response:
            require(response.status == expected_status, f"{path} returned HTTP {response.status}, expected {expected_status}")
            content_type = response.headers.get_content_type()
            body = response.read().decode("utf-8")
        if as_json:
            require(content_type == "application/json", f"{path} did not return JSON")
            document = json.loads(body)
            require(isinstance(document, dict), f"{path} did not return a JSON object")
            return document
        return content_type, body

    health = request("/health")
    require(health.get("status") == "ok", "GET /health did not report a healthy process")
    checks.append("GET /health reports a healthy process")
    ready = request("/ready")
    require(
        ready.get("status") == "ready" and ready.get("model_version") == metadata["model_version"],
        "GET /ready did not report the loaded release",
    )
    checks.append("GET /ready reports the selected release is loaded")

    info = request("/model-info")
    for name in ("algorithm", "release_id", "model_version", "threshold", "schema_version", "feature_columns", "class_mapping"):
        require(info.get(name) == metadata[name], f"/model-info returned a different {name}")
    limit = info.get("max_batch_size")
    require(type(limit) is int and limit == settings["max_batch_size"], "/model-info reports the wrong batch limit")
    checks.append("model info matches the frozen release and configured batch limit")

    content_type, html = request("/", as_json=False)
    page = UploadPage()
    page.feed(html)
    require(content_type == "text/html" and page.has_file_input, "GET / did not serve an HTML file upload form")
    checks.append("GET / serves the HTML upload page")

    monitoring = request("/monitoring/latest")
    status = monitoring.get("status")
    windows = monitoring.get("windows")
    require(status in {"pending", "available", "unavailable"} and isinstance(windows, list), "monitoring response has an invalid shape")
    if status in {"pending", "unavailable"}:
        require(not windows, "unavailable monitoring reported window results")
    if not project_path(settings["monitoring_snapshot"]).exists():
        require(status == "pending", "monitoring must report pending before a snapshot is published")
    checks.append(f"monitoring returns a structured {status} state")

    features = metadata["feature_columns"]
    require(fixture["feature_columns"] == features, "the parity fixture feature order differs from the release")
    examples = [dict(zip(features, row, strict=True)) for row in fixture["rows"]]
    expected = list(zip(fixture["scores"], fixture["decisions"], strict=True))
    require(len(examples) == len(expected) and len(examples) <= limit, "the parity fixture does not fit the configured batch")

    def check_score(result, wanted):
        expected_score, expected_decision = wanted
        require(isinstance(result, dict), "prediction result is not a JSON object")
        score = result.get("fraud_score")
        require(type(score) in {int, float} and 0 <= score <= 1, "result has no valid fraud score")
        require(isclose(score, expected_score, rel_tol=0, abs_tol=SCORE_TOLERANCE), "fraud score differs from Stage 2 parity")
        require(type(result.get("decision")) is int and result["decision"] == expected_decision, "decision differs from Stage 2 parity")
        require(result.get("threshold") == metadata["threshold"], "prediction used a different threshold")
        require(result.get("model_version") == metadata["model_version"], "prediction used a different model version")
        request_id = result.get("request_id")
        require(isinstance(request_id, str) and bool(request_id), "prediction has no request ID")
        score_differences.append(abs(score - expected_score))
        return request_id

    for decision in sorted(set(fixture["decisions"])):
        index = fixture["decisions"].index(decision)
        check_score(request("/predict", payload=examples[index]), expected[index])
    check_score(request("/predict", payload=dict(reversed(list(examples[0].items())))), expected[0])
    checks.append("single predictions match Stage 2, including reordered feature keys")

    batch = request("/predict-batch", payload={"transactions": examples})
    results = batch.get("results")
    require(isinstance(results, list) and len(results) == len(examples), "batch returned the wrong number of predictions")
    batch_id = batch.get("request_id")
    require(isinstance(batch_id, str) and bool(batch_id), "batch has no request ID")
    request_ids = {check_score(result, wanted) for result, wanted in zip(results, expected, strict=True)}
    require(len(request_ids) == len(results), "batch returned duplicate row request IDs")
    checks.append("batch scores and decisions match every frozen fixture row in order")

    at_limit = request("/predict-batch", payload={"transactions": [examples[0]] * limit})
    require(len(at_limit.get("results", [])) == limit, "batch rejected or dropped rows at the configured limit")
    check_score(at_limit["results"][0], expected[0])
    check_score(at_limit["results"][-1], expected[0])
    checks.append(f"batch accepts exactly {limit} transactions")

    valid = examples[0]
    invalid_transactions = {
        "extra label": {**valid, "Class": 1},
        "extra provenance": {**valid, "source_row_id": 1},
        "missing feature": {key: value for key, value in valid.items() if key != "V1"},
        "string instead of a number": {**valid, "V1": "1.5"},
        "boolean instead of a number": {**valid, "V1": True},
        "null instead of a number": {**valid, "V1": None},
        "NaN": {**valid, "V1": float("nan")},
        "infinity": {**valid, "V1": float("inf")},
        "negative Time": {**valid, "Time": -1},
        "negative Amount": {**valid, "Amount": -1},
    }

    def check_rejection(path, name, payload):
        try:
            failure = request(path, payload=payload, expected_status=422)
            detail = failure.get("detail")
            require(
                isinstance(detail, list) and bool(detail)
                and all(isinstance(item, dict) and isinstance(item.get("msg"), str) for item in detail),
                "validation response has no error message",
            )
        except CheckFailure as error:
            raise CheckFailure(f"{name}: {error}") from error

    for name, transaction in invalid_transactions.items():
        check_rejection("/predict", name, transaction)
        errors.append(f"single rejects {name}")
    invalid_batches = {
        "empty batch": [],
        "oversized batch": [valid] * (limit + 1),
        "mixed valid and invalid rows": [valid, invalid_transactions["extra label"]],
    }
    for name, transactions in invalid_batches.items():
        check_rejection("/predict-batch", name, {"transactions": transactions})
        errors.append(f"batch rejects {name}")

    samples = []
    for _ in range(20):
        started = perf_counter()
        result = request("/predict", payload=valid)
        samples.append((perf_counter() - started) * 1000)
        check_score(result, expected[0])

    return {
        "status": "passed",
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "base_url": base_url,
        "model_version": metadata["model_version"],
        "model_sha256": settings["model_sha256"],
        "threshold": metadata["threshold"],
        "feature_count": len(features),
        "fixture_rows": len(examples),
        "max_batch_size": limit,
        "monitoring_status": status,
        "checks": checks,
        "invalid_requests_rejected": errors,
        "score_tolerance": SCORE_TOLERANCE,
        "max_absolute_score_difference": max(score_differences),
        "single_prediction_latency_ms": {
            "scope": "warmed sequential loopback HTTP requests from the same host",
            "samples": len(samples),
            "p50": median(samples),
            "p95": quantiles(samples, n=20, method="inclusive")[18],
        },
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--report", default="reports/stage3/http_validation.json")
    args = parser.parse_args()
    try:
        report_path = project_path(args.report)
        result = check_api(local_base_url(args.base_url))
        output = json.dumps(result, indent=2, allow_nan=False) + "\n"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(output, encoding="utf-8")
    except (CheckFailure, URLError, OSError, ValueError, KeyError, TypeError) as error:
        print(f"Stage 3 HTTP validation failed: {error}", file=sys.stderr)
        return 1
    print(output, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
