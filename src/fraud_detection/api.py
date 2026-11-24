"""Serve the selected fraud model and its local CSV scoring page."""

from contextlib import asynccontextmanager
from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
import re
import tomllib
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, create_model

from .artifacts import load_bundle, score_bundle
from .data import file_sha256
from .schema import FEATURE_COLUMNS


LOGGER = logging.getLogger(__name__)
PAGE = Path(__file__).with_name("web") / "index.html"
MONITORING_WINDOW_LIMIT = 10


Transaction = create_model(
    "Transaction",
    __config__=ConfigDict(extra="forbid"),
    **{
        name: (float, Field(strict=True, allow_inf_nan=False, ge=0 if name in {"Time", "Amount"} else None))
        for name in FEATURE_COLUMNS
    },
)


class Prediction(BaseModel):
    request_id: str
    fraud_score: float
    decision: Literal[0, 1]
    threshold: float
    model_version: str


class BatchPrediction(BaseModel):
    request_id: str
    results: list[Prediction]


class MonitoringWindow(BaseModel):
    model_version: Annotated[str, Field(min_length=1)]
    scenario: Annotated[str, Field(min_length=1)]
    record_count: Annotated[int, Field(strict=True, ge=0)]
    drift_alert: Annotated[bool, Field(strict=True)]
    label_coverage: Annotated[float, Field(strict=True, allow_inf_nan=False, ge=0, le=1)] | None


class MonitoringSummary(BaseModel):
    status: Literal["pending", "available", "unavailable"]
    windows: list[MonitoringWindow] = Field(default_factory=list)


@dataclass(frozen=True)
class ServingConfig:
    release_dir: Path
    model_version: str
    model_sha256: str
    max_batch_size: int
    monitoring_snapshot: Path
    trace_tracking_uri: str | None
    trace_experiment_id: str | None


def _read_config(project_root: Path, config_path: Path) -> ServingConfig:
    def workspace_path(value: Path | str) -> Path:
        path = (project_root / value).resolve()
        if not path.is_relative_to(project_root):
            raise ValueError(f"Serving path must be inside the project: {value}")
        return path

    with workspace_path(config_path).open("rb") as stream:
        config = tomllib.load(stream)
    values = config["serving"]
    tracing = config.get("tracing", {})
    trace_uri = os.environ.get("FRAUD_TRACE_TRACKING_URI", tracing.get("tracking_uri"))
    experiment_id = os.environ.get("FRAUD_TRACE_EXPERIMENT_ID", tracing.get("experiment_id"))
    if experiment_id and (not trace_uri or not re.fullmatch(r"[0-9]+", experiment_id)):
        raise ValueError("Tracing requires a tracking URI and an existing MLflow experiment ID")
    model_version = values["model_version"]
    checksum = values["model_sha256"]
    limit = values["max_batch_size"]
    if not isinstance(model_version, str) or not model_version.strip():
        raise ValueError("Configure a nonempty model version")
    if not isinstance(checksum, str) or re.fullmatch(r"[0-9a-f]{64}", checksum) is None:
        raise ValueError("Configure a lowercase SHA-256 digest for model.pkl")
    if type(limit) is not int or limit < 1:
        raise ValueError("Configure a positive batch limit")
    return ServingConfig(
        release_dir=workspace_path(values["release_dir"]),
        model_version=model_version,
        model_sha256=checksum,
        max_batch_size=limit,
        monitoring_snapshot=workspace_path(values["monitoring_snapshot"]),
        trace_tracking_uri=trace_uri,
        trace_experiment_id=experiment_id,
    )


def _require_bundle(request: Request) -> dict:
    bundle = getattr(request.app.state, "bundle", None)
    if bundle is None:
        raise HTTPException(status_code=503, detail="The scoring model is not ready")
    return bundle


def _score_with_trace(bundle: dict, frame: pd.DataFrame, destination):
    if destination is None:
        return score_bundle(bundle, frame)

    import mlflow

    with mlflow.start_span(
        name="fraud.score", span_type="TASK", trace_destination=destination,
        attributes={"model_version": bundle["model_version"]},
    ) as span:
        span.set_inputs({"transaction_count": len(frame)})
        try:
            scores, decisions = score_bundle(bundle, frame)
        except Exception as exc:
            # Keep exception details out of the trace since they may contain input data.
            failure = exc
            span.set_status("ERROR")
        else:
            span.set_outputs({"scored_count": len(scores)})
            return scores, decisions
    raise failure


def _predict(request: Request, transactions: list[BaseModel]) -> list[Prediction]:
    bundle = _require_bundle(request)
    records = [record.model_dump() for record in transactions]
    frame = pd.DataFrame.from_records(records, columns=FEATURE_COLUMNS)
    try:
        scores, decisions = _score_with_trace(bundle, frame, request.app.state.trace_destination)
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=[{
                "loc": ["body"],
                "msg": "Transactions could not be scored with the supplied numeric values",
                "type": "scoring_value",
            }],
        ) from exc
    return [
        Prediction(
            request_id=uuid4().hex,
            fraud_score=float(score),
            decision=int(decision),
            threshold=bundle["threshold"],
            model_version=bundle["model_version"],
        )
        for score, decision in zip(scores, decisions, strict=True)
    ]


def _read_monitoring_snapshot(path: Path) -> MonitoringSummary:
    try:
        with path.open(encoding="utf-8") as stream:
            records = json.load(stream)["windows"]
        if not isinstance(records, list):
            raise ValueError("Expected a list of monitoring windows")
        windows = [MonitoringWindow.model_validate(row) for row in records[:MONITORING_WINDOW_LIMIT]]
    except FileNotFoundError:
        return MonitoringSummary(status="pending")
    except (OSError, KeyError, TypeError, ValueError) as exc:
        LOGGER.warning("Monitoring snapshot could not be read: %s", type(exc).__name__)
        return MonitoringSummary(status="unavailable")
    return MonitoringSummary(status="available" if windows else "pending", windows=windows)


def create_app(project_root: Path | None = None, config_path: Path | None = None) -> FastAPI:
    """Create a serving process bound to one configured model release."""
    config_path = config_path or Path(os.environ.get("FRAUD_SERVING_CONFIG", "configs/stage3.toml"))
    settings = _read_config((project_root or Path.cwd()).resolve(), config_path)
    BatchInput = create_model(
        "BatchInput",
        __config__=ConfigDict(extra="forbid"),
        transactions=(list[Transaction], Field(min_length=1, max_length=settings.max_batch_size)),
    )

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        application.state.bundle = None
        application.state.trace_destination = None
        if settings.trace_experiment_id:
            import mlflow
            from mlflow.entities.trace_location import MlflowExperimentLocation

            mlflow.set_tracking_uri(settings.trace_tracking_uri)
            application.state.trace_destination = MlflowExperimentLocation(experiment_id=settings.trace_experiment_id)
        try:
            if file_sha256(settings.release_dir / "model.pkl") != settings.model_sha256:
                raise ValueError("Configured model.pkl SHA-256 differs from the deployed file")
            bundle = load_bundle(settings.release_dir)
            if bundle["model_version"] != settings.model_version or bundle["release_id"] != settings.release_dir.name:
                raise ValueError("Configured model or release identity differs from the bundle")
            application.state.bundle = bundle
        except Exception:
            LOGGER.exception("Failed to load the configured fraud model release")
        try:
            yield
        finally:
            application.state.bundle = None
            if application.state.trace_destination is not None:
                mlflow.flush_trace_async_logging()

    application = FastAPI(title="Credit Card Fraud Detection", lifespan=lifespan)

    @application.exception_handler(RequestValidationError)
    async def invalid_request(_request: Request, error: RequestValidationError) -> JSONResponse:
        errors = [{key: item[key] for key in ("loc", "msg", "type")} for item in error.errors()]
        return JSONResponse(status_code=422, content={"detail": errors})

    @application.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(PAGE, media_type="text/html")

    @application.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @application.get("/ready")
    def ready(request: Request) -> dict[str, str]:
        bundle = _require_bundle(request)
        return {"status": "ready", "model_version": bundle["model_version"]}

    @application.get("/model-info")
    def model_info(request: Request) -> dict:
        bundle = _require_bundle(request)
        fields = ("algorithm", "release_id", "model_version", "threshold", "schema_version", "feature_columns", "class_mapping")
        return {**{name: bundle[name] for name in fields}, "max_batch_size": settings.max_batch_size}

    @application.post("/predict")
    def predict(transaction: Transaction, request: Request) -> Prediction:
        return _predict(request, [transaction])[0]

    @application.post("/predict-batch")
    def predict_batch(payload: BatchInput, request: Request) -> BatchPrediction:
        return BatchPrediction(request_id=uuid4().hex, results=_predict(request, payload.transactions))

    @application.get("/monitoring/latest")
    def latest_monitoring() -> MonitoringSummary:
        return _read_monitoring_snapshot(settings.monitoring_snapshot)

    return application


app = create_app()
