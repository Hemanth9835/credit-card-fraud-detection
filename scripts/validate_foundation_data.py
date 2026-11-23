"""Check Stage 1 data provenance and save the reusable real-data split."""

import argparse
import json
from pathlib import Path
import tomllib
from uuid import uuid4

from fraud_detection.data import DataConfig, encode_split_csv, validate_source_and_split

ROOT = Path(__file__).resolve().parents[1]


def project_path(value: str | Path) -> Path:
    path = (ROOT / value).resolve()
    if ROOT not in path.parents:
        raise ValueError(f"Path must be inside the project folder: {value}")
    return path


def write_evidence(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.read_bytes() == content:
        return
    pending = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    with pending.open("xb") as stream:
        stream.write(content)
    pending.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/foundation.toml"))
    args = parser.parse_args()

    try:
        config_path = project_path(args.config)
        with config_path.open("rb") as stream:
            data = tomllib.load(stream)["data"]
        config = DataConfig(
            source_csv=project_path(data["source_csv"]),
            bundle_dir=project_path(data["bundle_dir"]),
            validation_fraction=data["validation_fraction"],
            split_seed=data["split_seed"],
        )
        split_path = project_path(data["split_manifest"])
        report_path = project_path(data["validation_report"])
        protected = {config_path, config.source_csv, config.bundle_dir}
        for output in (split_path, report_path):
            if output in protected or config.bundle_dir in output.parents:
                raise ValueError(f"Evidence path overlaps the source inputs: {output}")
        if split_path == report_path:
            raise ValueError("Split and validation report paths must differ")
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))

    try:
        split, report = validate_source_and_split(config)
        content, digest = encode_split_csv(split)
        write_evidence(split_path, content)
        report["split_manifest"] = split_path.relative_to(ROOT).as_posix()
        report["split_manifest_sha256"] = digest
    except (OSError, KeyError, TypeError, ValueError) as exc:
        report = {"status": "failed", "error": str(exc)}

    report["source_csv"] = config.source_csv.relative_to(ROOT).as_posix()
    output = json.dumps(report, indent=2) + "\n"
    write_evidence(report_path, output.encode("utf-8"))
    print(output, end="")
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
