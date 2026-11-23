# Credit Card Fraud Detection MLOps Project Plan

Planning date: 23 November 2026

Build a reproducible fraud detection service around the notebook: validate and prepare data, compare models in MLflow, select a model that balances fraud detection quality and speed, export its fitted pipeline to a pickle file, serve predictions through FastAPI and a UI, and monitor the deployed version through CI/CD and drift checks.

Random Forest is the starting baseline. The final model will be chosen through comparable experiments and measured latency. The first release will run locally with Docker Compose; the same containers can then be deployed to a selected cloud host.

This plan defines future implementation work. It does not start training, install packages, publish a service, or create a production model artifact.

## Starting position

The source dataset contains 284,807 transactions, 492 fraud cases, 30 numeric predictors and the `Class` label. Its original CSV remains unchanged. The notebook has local path and LightGBM API compatibility fixes; 32 of 56 code cells completed in the full run before long training was stopped on request. Random Forest completed its fit on the notebook's full training split and reproduced its saved label-based score. Random Forest, AdaBoost, CatBoost and XGBoost passed reduced fit/predict checks. LightGBM 4.7.0 currently fails in its native library, including on tiny synthetic input, and is excluded from the initial selection until that environment issue is resolved.

The notebook remains the research reference. The application will use reusable Python modules. Its current metric comparisons, LightGBM fold feature importance and stale written results require correction in those modules before final model selection.

The existing synthetic data bundle provides 100,000 simulated transactions, baseline and drift scenarios, independent real reference/holdout partitions and CI fixtures. Its saved validation report records 202 passed checks. Synthetic scenarios support software and monitoring demonstrations; they are not additional real transactions or evidence of production accuracy.

## Architecture

```mermaid
flowchart TD
    A[Original CSV and split manifest] --> B[Schema validation and data preparation]
    B --> C[Training and validation pipelines]
    C --> D[MLflow experiments and model registry]
    D --> E[Selected pipeline and model.pkl bundle]
    E --> F[Versioned release and Docker image]
    F --> G[FastAPI prediction service]
    H[Streamlit UI] --> G
    G --> I[Prediction results and model version]
    G --> J[Prediction and service logs]
    K[Later ground truth labels] --> L[Monitoring pipeline]
    J --> L
    M[Frozen real reference and drift scenarios] --> L
    L --> N[Drift and performance reports]
    N --> O[Review and retraining request]
    O --> C
    P[GitHub Actions] --> Q[Tests and container build]
    Q --> F
```

FastAPI is the inference backend. Streamlit is the user interface and calls FastAPI, so both interactive and batch users receive the same preprocessing, score, threshold and model version. MLflow stores experiment lineage and model versions; prediction logs and monitoring reports track behavior after deployment.

| Component | Initial choice | Responsibility |
| --- | --- | --- |
| Runtime | Dedicated Python 3.11 environment with pinned dependencies | Reproducible training and serving without changing the existing global environment |
| Model pipeline | pandas, NumPy and scikit-learn Pipeline; compatible XGBoost/CatBoost candidates | Data validation, fitted preprocessing, training and prediction |
| Experiment tracking | MLflow Tracking and Model Registry | Parameters, results, artifacts, lineage and candidate selection |
| API | FastAPI, Pydantic and Uvicorn | Validated single and bounded batch prediction requests |
| UI | Streamlit | Samples, CSV upload, results, model information and monitoring views |
| Packaging | Docker and Docker Compose | API, UI and persistent MLflow services |
| CI/CD | GitHub Actions | Software tests, container builds, release checks and deployment |
| Monitoring | Explicit drift statistics and Evidently reports | Data quality, feature/score drift and performance when labels arrive |
| Runtime records | Structured JSON logs and versioned CSV windows initially | Requests, scores, decisions, model versions and monitoring inputs |

MLflow will use a SQL backend for run/registry metadata and a separate persistent artifact directory. SQLite is sufficient for the initial single-user deployment; a shared deployment can move to PostgreSQL and object storage. Both stores need persistent volumes and backup/restore checks. [MLflow backend stores](https://mlflow.org/docs/latest/self-hosting/architecture/backend-store/), [artifact stores](https://mlflow.org/docs/latest/self-hosting/architecture/artifact-store/)

## Data contract and preprocessing

The model input is `Time`, `V1` through `V28`, and `Amount`, in a recorded order. `Class` is the training/evaluation label. Request IDs, source-row IDs, scenario names and other provenance remain outside the predictor matrix.

The V columns are already anonymized PCA features. The original transformation is unavailable, so this application accepts transactions in the supplied dataset schema. It cannot derive V1–V28 from ordinary card number, merchant and amount fields.

Data preparation will:

1. Verify column names, numeric types, finite values, nonnegative Time/Amount and binary training labels. Record dataset hashes and row/class counts.
2. Preserve the existing source partitions. Split the generation pool into grouped, stratified training and validation sets. Keep identical predictor groups together. Reserve `reference.csv` for monitoring and `holdout.csv` for the final real-data test.
3. Record source membership and split hashes so every candidate uses the same partitions. A temporal stress evaluation within development data can examine future-transaction behavior without using the reserved holdout for tuning.
4. Keep generated scenarios out of model selection and real holdout metrics. Never randomly split the combined synthetic master into model train/test sets because related parent transactions recur across scenarios.
5. Fit learned transforms only on training data. Use scaling for the linear baseline; use a passthrough path for tree models unless experiments justify a transformation. Avoid adding another PCA step or automatic resampling to the existing PCA features.
6. Apply the fitted preprocessing through the same pipeline during inference. Reject incomplete/invalid prediction inputs by default; any later imputation policy must be explicit, trained and versioned.

Pipelines help keep fitted preprocessing confined to the appropriate training partition. [Scikit-learn leakage guidance](https://scikit-learn.org/stable/common_pitfalls.html)

The provided real holdout may already have appeared in the exploratory notebook's earlier full-source split. A fresh project model must exclude that holdout from every fit and selection step. Export the exact fitted pipeline and threshold evaluated for release; a later refit creates a new candidate requiring evaluation.

## Experiments and final model selection

Start with a dummy baseline, a scaled Logistic Regression speed baseline, the notebook Random Forest baseline, shallow XGBoost and a bounded CatBoost candidate. Retain AdaBoost as an optional comparison. Include LightGBM only after a clean environment passes its native smoke check.

Use two experiment stages:

- **Screening:** reproducible development subsets, capped estimator counts, fixed CPU limits and a small search space. Start with at most 12 trials, a two-minute per-trial cap and a 20-minute total screening budget. Record timeouts as outcomes. These are proposed compute budgets, adjustable before execution.
- **Finalists:** train the most promising two candidates on the full approved training partition. Agree a separate run budget before starting these longer jobs. Routine CI will not run them.

Compare continuous fraud scores consistently. Use average precision as the main ranking metric, supported by the precision–recall curve, fraud recall, precision, F1, false positives per 10,000 transactions, confusion counts and ROC-AUC. Calculate ROC-AUC from probabilities or continuous decision scores. Report transaction counts and fraud counts beside metrics, with uncertainty estimates where feasible.

Choose the classification threshold using validation data and an agreed minimum fraud recall plus a precision or alert-volume requirement. An absolute business quality gate remains a project decision; historical ROC-AUC values do not establish it.

First filter candidates against the agreed detection and latency gates, then select the highest validation average precision among those that qualify. Within a predefined average-precision near-tie margin, prefer lower measured p95 serving latency and then a smaller artifact. Record that margin before comparing candidates, and record training duration separately from prediction speed. Freeze the model, preprocessing and threshold before the final holdout test. If the test fails the release criteria, record that failure and investigate without tuning against the same test data.

Benchmark candidates on the same machine and CPU allocation, with identical input batches, warm-up and concurrency. Capture warm p50/p95/p99 latency, throughput, peak memory, startup/load time, training time and artifact size. A provisional demo target is warm single-record API p95 at or below 100 ms under one concurrent client; test five-client load separately. This is a target to measure, not an achieved result.

## MLflow experiment records

Create separate experiments for model selection, smoke tests and monitoring. Tag every run with dataset type so synthetic or reduced-data results cannot be mistaken for final real-data results.

| Record | Required contents |
| --- | --- |
| Identity | Run name, algorithm, seed, Git commit, environment/dependency versions |
| Data | Source hash, schema version, split hashes, row/class counts, real/synthetic tag |
| Configuration | Preprocessing, hyperparameters, class weights, feature order and trial budget |
| Quality | Average precision, precision, recall, F1, ROC-AUC, confusion counts and selected threshold |
| Speed | Training seconds, prediction latency percentiles, throughput, memory and pickle size |
| Artifacts | Pipeline/model, pickle bundle, PR/ROC plots, confusion matrix, evaluation JSON, split manifest, model signature and input example |
| Outcome | Completed, failed, timed out or rejected; selection reason and validation status |

Use the registered model name `credit-card-fraud-detector` and `candidate`/`champion` aliases for review and selection. Resolve the chosen alias to a fixed model version when preparing a release. Record that immutable version in the deployment manifest; changing an alias alone must not change a running API. [MLflow registry workflow](https://mlflow.org/docs/latest/ml/model-registry/workflow/)

## Pickle artifact and release bundle

Produce `model.pkl` only after selecting and fitting the candidate. It will contain a bundle with the fitted preprocessing/model pipeline, decision threshold, ordered feature names, schema version, positive-class mapping and model identity. Also export readable metadata beside the pickle.

```text
artifacts/releases/<release_id>/
  model.pkl
  model_metadata.json
  metrics.json
  input_schema.json
  requirements.lock.txt
  deployment_manifest.json
  checksums.sha256
```

Link the bundle to its MLflow run and registered model version. Log the fitted model in the corresponding MLflow model flavor, and log the pickle/release files as artifacts from the same run. The deployment manifest will identify the exact artifact path and checksum so registry lineage and the served pickle stay aligned.

Serialization acceptance checks must reload the pickle in a fresh process, reproduce scores within a documented numerical tolerance, preserve threshold decisions, validate feature order and class mapping, and verify dependency versions. Load only artifacts generated by this project's trusted training/release workflow; pickle can execute code during loading and requires a compatible environment. [Scikit-learn model persistence](https://scikit-learn.org/stable/model_persistence.html)

## FastAPI and user interface

Load the selected bundle once during FastAPI startup through its lifespan handler. Readiness must fail clearly if the artifact is absent, corrupt or incompatible. Predictions must not trigger training. [FastAPI lifespan documentation](https://fastapi.tiangolo.com/advanced/events/)

| Endpoint | Planned behavior |
| --- | --- |
| `GET /health` | Process health |
| `GET /ready` | Model loaded, checksum/schema accepted and inference ready |
| `GET /model-info` | Algorithm, exact model version, release, threshold and schema |
| `POST /predict` | Validate 30 features; return request ID, fraud score, decision, threshold and version |
| `POST /predict-batch` | Validate bounded batches and return aligned per-row results |
| `GET /metrics` | Request/error/latency and model-version metrics |
| `POST /feedback` | Optional controlled ingestion of later ground truth by request ID |

Use `fraud_score` in responses. Describe it as a calibrated probability only if calibration is evaluated and included in the exported pipeline. Keep API batch limits, validation errors and readiness behavior explicit.

The Streamlit UI will provide sample transaction selection, CSV upload and preview, single/batch scoring, score/decision summaries, scored CSV download, deployed-model details and drift-report links. An uploaded labeled CSV may retain Class separately for evaluation; Class must never enter the model's feature input. Named features will be placed in the stored order before prediction.

This interface suits PCA-feature data better than requiring users to manually enter 30 values. It will show a clear model-not-ready state before the first approved artifact exists.

## Pipelines and CI/CD

Implement independent entry points for data validation, training, evaluation, benchmarking, artifact export, batch scoring, monitoring and release. Each will accept configuration files and produce machine-readable results. Start with Python CLIs and GitHub Actions orchestration; add a separate scheduler only when recurring execution is needed.

| Workflow | Trigger | Work and result |
| --- | --- | --- |
| Pull request CI | Code pull request | Lint, meaningful unit tests, schema/invalid-fixture checks, fitted preprocessing and pickle parity, API tests, Docker build/smoke check |
| Training workflow | Manual request or approved data/version change | Validate data, enforce trial budgets, train/evaluate, log all runs to MLflow and register a qualifying candidate |
| Deployment workflow | Selected release after checks pass | Resolve model version, build an image, run staging smoke/load checks, deploy the versioned release and verify readiness |
| Monitoring workflow | Manual demo replay; scheduled windows when deployed | Validate current records, compare to the frozen reference, store reports and raise review signals |

Use the small deterministic CI fixtures for software tests. Cover missing columns, null/nonfinite values, invalid amounts/labels, feature ordering, threshold boundary behavior, single/batch consistency and artifact reload. Enriched CI fixtures do not measure natural-rate fraud performance. Hardware-dependent latency benchmarking belongs in a controlled performance job rather than a brittle unit test.

Release gates are: reproducible lineage, acceptable agreed model quality, schema compatibility, matching pickle predictions, passing API/container checks, and the documented latency target on the chosen host. Never start full dataset retraining on every pull request.

For deployment tracking, record release ID, environment, Git commit, image digest, MLflow run/model version, bundle checksum, threshold, schema, deployment time, previous release and smoke-test outcome. Rollback restores the previous image and exact model bundle together, followed by readiness and known-input checks. Test this rollback during the project demonstration.

## Drift and deployed model monitoring

Monitor four related areas separately:

| Area | Signals | Response |
| --- | --- | --- |
| Data quality | Schema failures, missing/nonfinite values, invalid ranges and rejected requests | Surface validation errors and investigate broken inputs |
| Data and prediction drift | Feature distributions, fraud-score distribution and predicted alert rate | Create a report and request investigation |
| Service behavior | Latency, throughput, errors, readiness and loaded model version | Diagnose the release; rollback when operational criteria fail |
| Labeled performance | Precision, recall, average precision, missed fraud and fraud amount by window/version | Compare against the champion's agreed quality requirements |

Use the existing real `reference.csv` as a frozen, versioned monitoring benchmark and preserve `holdout.csv` for final model evaluation. Join later labels using request IDs and retain the model version used at prediction time. When a window has too few observations or fraud labels, report insufficient data rather than a misleading performance conclusion.

Replay the existing baseline, mild shift, strong shift, fraud-rate shift and gradual shift scenarios. Keep the current demo's explicit empirical KS distance threshold of 0.05 and absolute labeled fraud-rate change of 0.003 as configurable simulation gates. These are distances/rate differences, not p-values or universal production cutoffs. Tune operational window sizes, thresholds and alert persistence against baseline behavior before adopting them for a live service.

Configure Evidently tests and thresholds explicitly so its report matches the intended rules; its default method depends on column type and reference size. Log JSON/HTML reports in MLflow monitoring runs, including current/reference hashes, window size, feature results and deployed version. [Evidently drift methods](https://docs.evidentlyai.com/metrics/explainer_drift)

Treat Time carefully because it is elapsed seconds from the source dataset, not a calendar timestamp. Expected time progression needs separate handling. Distribution changes alone do not establish accuracy loss or concept drift. Genuine later labels support model-quality assessment. A drift alert opens an investigation or retraining request; a newly trained candidate must still pass release gates.

## Delivery phases and completion evidence

Indicative effort is 11–15 focused working days, commonly spread across 3–4 weeks. This is a planning estimate rather than a committed deadline.

| Phase | Effort | Deliverables | Completion evidence |
| --- | --- | --- | --- |
| 1 Foundation | 1 day | Repository structure, dedicated environment, configuration and schema | Small environment smoke checks and preserved source hashes |
| 2 Data and evaluation | 1–2 days | Reusable validation/preprocessing, grouped split manifest and metric functions | No group overlap; all candidates share splits; invalid inputs fail correctly |
| 3 MLflow setup | 1 day | Tracking server, persistent SQL/artifact stores and run schema | A bounded experiment is visible with parameters, metrics and artifacts |
| 4 Model selection and export | 2–3 days | Bounded comparisons, validation threshold, final test and model.pkl bundle | Documented quality/speed choice, reproducible lineage and pickle reload parity |
| 5 API and UI | 2 days | Single/batch API, model-info/readiness and Streamlit views | UI-to-API scoring works with the same artifact and feature contract |
| 6 Packaging and deployment | 1–2 days | Docker Compose, deployment manifest and selected hosting configuration | Persistent tracking data, readiness after restart and recorded model/image versions |
| 7 CI/CD | 1–2 days | PR tests, separate training workflow and release/rollback workflow | Passing fixture/container checks and a demonstrated rollback |
| 8 Monitoring and handover | 2 days | Drift replay, labeled-performance path, reports and runbook | Baseline/shift demonstrations, version-linked reports and a repeatable project walkthrough |

MLflow setup precedes candidate comparisons so experiment history is captured from the start. CI checks can be added incrementally as each module is implemented. Kubernetes and Kafka are optional later extensions; they are not needed for this first release.

## Planned repository structure

```text
Project/
  credit-card-fraud-detection-predictive-models.ipynb
  configs/                 data, model, experiment, serving and drift settings
  src/fraud_detection/
    data.py                schema, provenance and split handling
    preprocessing.py       fitted transformations and feature selection
    train.py               bounded candidate training
    evaluate.py            metrics and validation threshold selection
    benchmark.py           controlled latency and resource measurements
    artifacts.py           pickle bundle, metadata and checksums
    inference.py           shared single/batch scoring
    monitoring.py          drift and later-label evaluation
  api/                     FastAPI app, request schemas and lifespan loading
  ui/                      Streamlit application calling the API
  pipelines/               validation, training, scoring, monitoring and release CLIs
  tests/                   unit, integration and fixture checks
  .github/workflows/       application CI, model training and deployment
  docker/                  API, UI and tracking service build definitions
  compose.yaml
  data/creditcard_synthetic_v1/   existing bundle and CI fixtures
  scripts/                 existing generation and independent validation scripts
  artifacts/               versioned release bundles, excluded from ordinary source commits
  reports/                 experiment, benchmark and drift outputs
  docs/                    project plan, architecture, API contract and runbook
  review/                  existing notebook audit and verification evidence
```

The directories above are planned additions; the current data/scripts/review content will be retained. Large datasets, pickle artifacts, local MLflow databases and secrets will be kept out of ordinary Git commits and stored/versioned through manifests and artifact storage.

## Decisions before implementation

Confirm the precision/recall or alert-volume objective, quality near-tie margin, acceptable finalist-training budget, intended deployment host and budget, and whether the first release is a demonstration or a service used by others. Defaults for this plan are a local Docker deployment, Streamlit UI, Random Forest baseline and small bounded experiments.

The first implementation milestone is the dedicated environment, schema checks and reusable data/evaluation pipeline, followed by a short MLflow-tracked baseline experiment. Full finalist training and public/cloud deployment are later milestones.

Project completion means a user can submit a valid transaction or CSV, receive a versioned score/decision from the chosen pickle bundle, trace that model to its MLflow experiment, inspect deployment and drift status, and reproduce a tested release and rollback.
