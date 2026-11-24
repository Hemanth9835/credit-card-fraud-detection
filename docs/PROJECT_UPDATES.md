# Project updates

This log follows the eight stages in the [project checklist](PROJECT_CHECKLIST.md). The [24-hour project plan](PROJECT_PLAN.md) defines the scope. Each stage records changes, validation evidence and any open items.

## Stage 1 Foundation (hours 0–2)

### Changes

- Set up the `src/fraud_detection` package, Python 3.11 environment definition, pinned dependencies and shared [Foundation configuration](../configs/foundation.toml).
- Restored `data/creditcard.csv` from the existing project export. Its SHA-256 matches the source digest in the synthetic bundle manifest.
- Added the ordered feature contract and a repeatable data check that records training and validation membership within the real generation pool. The real reference and holdout keep their original assignments.
- Added local MLflow tracking and a smoke check for the run metadata and artifact. SQLite metadata and the artifact store live under `.runtime/mlflow/`.
- Added a single-broker Kafka configuration and a smoke check for topic creation and a producer/consumer round trip.

### Validation evidence

- Python 3.11.9 ran from `.venv`. The application package imported from `src`, and the four direct dependencies matched their pins. `uv pip check` passed for all 93 installed packages. A locked offline sync check found no changes to make.
- The restored source SHA-256 is `76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89`. The existing ZIP also matched its SHA-256 sidecar.
- The data check verified all 284,807 real transactions, the 30 ordered predictors, the separate `Class` label and the source partition assignments. All 100,000 synthetic parents trace to the generation pool. The valid fixture passed, and each of the four invalid fixtures failed for its expected reason. [Data validation report](../reports/stage1/data_validation.json)
- The configured 80/20 grouped split of the real generation pool yielded 136,702 training rows with 238 frauds and 34,161 validation rows with 60 frauds. The original reference and holdout contain 56,975 and 56,969 rows respectively, each with 97 frauds. No predictor group crosses these four sets. A second run reproduced the split and report byte for byte. [Development split](../reports/stage1/development_split.csv)
- The existing independent bundle validator passed all 202 checks against the restored original CSV. [Bundle validation report](../reports/stage1/bundle_validation.json)
- MLflow 3.18.0 stored the smoke run's parameter, metric and artifact. After a server restart, the same run ID and artifact SHA-256 were retrieved over HTTP. The smoke command records its run URL in the report, which avoids the Unicode console banner that failed in the first Windows run. [MLflow report](../reports/stage1/mlflow.json)
- The `apache/kafka:4.1.2` Compose container started healthy. The pinned Confluent client created `stage1-foundation-smoke` with one partition and one replica, received a producer acknowledgment, and read back the exact message from partition 0. The portable broker also passed an earlier round trip. [Kafka report](../reports/stage1/kafka.json)

### Reproduce the environment and data checks

Run from the project root in PowerShell with Python 3.11 and `uv` available.

```powershell
$env:UV_CACHE_DIR = Join-Path $PWD '.runtime/uv-cache'
$env:UV_PYTHON_DOWNLOADS = 'never'
uv sync --locked --python 3.11
uv pip check --python .venv/Scripts/python.exe
uv sync --locked --offline --check --python 3.11
& ./.venv/Scripts/python.exe -B scripts/validate_foundation_data.py
& ./.venv/Scripts/python.exe -B scripts/validate_creditcard_dataset.py --dataset-dir data/creditcard_synthetic_v1 --source data/creditcard.csv --report reports/stage1/bundle_validation.json
```

### Reproduce the MLflow check

Start the server in one PowerShell terminal and run the smoke check in another.

```powershell
& ./.venv/Scripts/python.exe -B scripts/mlflow_foundation.py server
```

```powershell
& ./.venv/Scripts/python.exe -B scripts/mlflow_foundation.py smoke
```

After restarting the server, run `smoke --run-id <run_id>` with the ID from the smoke report to verify persistence.

### Reproduce the Kafka check

Run the pinned Apache Kafka image with Docker Compose and check the broker from the project environment.

```powershell
docker compose config --quiet
docker compose up -d --wait --wait-timeout 180 kafka
& ./.venv/Scripts/python.exe -B scripts/check_kafka.py --timeout 30
```

The broker uses port `9092` on loopback. Compose stores broker data under `.runtime/kafka-compose/data/`. When Docker is unavailable, the same Apache Kafka release can run with a portable Java runtime. Verify the Kafka SHA-512 and Temurin SHA-256 against the publishers' checksum files and extract both archives to `.runtime/kafka-downloads/`. With port `9092` free, run `& ./scripts/start_kafka_local.ps1` in one terminal, then run the same Python smoke check in a second terminal. The local broker stores its state under `.runtime/kafka-local/`. [Kafka 4.1.2 archive](https://archive.apache.org/dist/kafka/4.1.2/), [Temurin 21.0.13.1 release](https://github.com/adoptium/temurin21-binaries/releases/tag/jdk-21.0.13.1%2B2)

## Stage 2 Batch training and model export (hours 2–5)

### Changes

- Reused the Stage 1 grouped split for both model comparisons. The loader verifies the source, split and provenance hashes and returns only the 30 ordered predictors to the pipelines. The real holdout has a separate loader that verifies its hash and class counts.
- Added scaled Logistic Regression and a 48-tree Random Forest capped at depth 12. Both use one CPU thread, with a five-minute per-fit limit and a fifteen-minute total fitting limit. The bounded runner records worker timeouts and failures in MLflow.
- Set demonstration gates before training. Validation recall must reach 0.75, precision 0.50 and warm singleton pipeline p95 latency at most 25 ms. The threshold maximizes validation F1 within the precision and recall gates. Average precision ranks qualifying models. Within 0.01 AP of the leader, lower p95 latency takes priority, followed by smaller fitted pickle size. The benchmark measures the prepared singleton pipeline call; API latency is measured when the API exists. [Stage 2 configuration](../configs/stage2.toml)
- Added versioned bundle export and fresh-process verification. The bundle captures the fitted pipeline, threshold, feature order, class mapping, model version and MLflow run ID. It includes an input schema, lock file, metrics, checksums and validation parity fixture.

### Validation and selection results

Both fits used 136,702 training rows with 238 frauds and 34,161 validation rows with 60 frauds. Both finished within their caps, with 66.90 seconds of total fitting time. MLflow experiment 2 contains the two completed runs, their shared split identity, parameters, quality metrics, latency and artifact sizes. [Training report](../reports/stage2/training.json)

| Candidate | Validation AP | Precision | Recall | ROC-AUC | Warm p95 | Fit time | Fitted pickle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.7495 | 71.21% | 78.33% | 0.9594 | 5.00 ms | 0.62 s | 2,314 bytes |
| Random Forest | 0.8004 | 80.95% | 85.00% | 0.9619 | 48.94 ms | 66.28 s | 474,010 bytes |

Random Forest exceeded the 25 ms p95 gate. Logistic Regression passed all three validation gates and was frozen at a threshold of `0.05610253664753913` with MLflow run ID `c8eec4be2f9f48879184fc910dffd1ae`. [Frozen selection](../reports/stage2/selection.json)

The frozen model was evaluated once on 56,969 real holdout transactions, including 97 frauds. It detected 78 frauds, missed 19, and raised 42 false alerts. Precision was 65.00%, recall 80.41%, average precision 0.7473 and ROC-AUC 0.9762. Both holdout demo quality gates passed. [Holdout report](../reports/stage2/holdout.json)

Release `stage2-c8eec4be2f9f` reproduced all 24 validation-fixture scores and decisions in a fresh process. Maximum absolute score difference was `0.0` at a tolerance of `1e-12`. The verifier also checked feature order, dependency versions and checksums. The 4,266-byte `model.pkl` downloaded from MLflow matched the local release byte for byte. [Model bundle](../artifacts/releases/stage2-c8eec4be2f9f/model.pkl), [Release metadata](../artifacts/releases/stage2-c8eec4be2f9f/model_metadata.json)

### Reproduce the Stage 2 checks

Start the project-local MLflow server with the Foundation command, then run the training entry point from the project root in another terminal.

```powershell
& ./.venv/Scripts/python.exe -B scripts/train_stage2.py
```

The runner records the frozen selection before reading the real holdout. If export or MLflow upload needs to be retried, rerunning the command reuses the frozen selection and recorded holdout metrics. To verify an exported release independently, run `& ./.venv/Scripts/python.exe -B -m fraud_detection.artifacts <release-dir>` with its release directory.

## Stage 3 FastAPI and UI (hours 5–7)

### Changes

- Added a local FastAPI service pinned to the Stage 2 Logistic Regression release and its `model.pkl` SHA-256. The process verifies and loads the bundle during startup. `/health` reports process health, while `/ready` and `/model-info` reflect the loaded model. [FastAPI lifespan documentation](https://fastapi.tiangolo.com/advanced/events/)
- Added `/predict` for one JSON object of named features and `/predict-batch` for `{"transactions": [...]}` with 1 to 1,000 rows. Both use the same fitted scorer. They order inputs by the bundle schema, reject labels and provenance, and return an ID, score, decision, threshold and model version for each prediction.
- Added one HTML page at `/` that reads a CSV, previews the rows, submits the predictors to the batch endpoint, and offers a scored CSV download. The CSV limit is 2 MiB and 1,000 rows. An optional `Class` column stays on its original row in the download.
- Added `/monitoring/latest` and a small table on the page. The endpoint reports `pending` until monitoring publishes `.runtime/monitoring/latest.json`. The snapshot contract is `{"windows": [...]}` with newest rows first. Each row carries `scenario`, `model_version`, `record_count`, `drift_alert` and `label_coverage` as a fraction from 0 to 1 or `null`.

### Validation evidence

- The live API matched the Stage 2 scores and decisions for all 24 parity rows, including reversed JSON feature order. The largest absolute score difference was `4.44e-16` at a tolerance of `1e-12`. It accepted exactly 1,000 transactions and returned validation errors for all 13 invalid request cases. Warm single-record loopback HTTP p95 was 31.09 ms over 20 sequential requests. [HTTP validation report](../reports/stage3/http_validation.json)
- The browser previewed and scored three synthetic rows from a quoted CSV with reversed feature columns. It flagged one row and displayed the exact model version and threshold. A second CSV with `V14` missing showed a validation error and disabled scoring. The scored CSV generator also passed a JavaScript check for preserved labels, row order, and the five appended prediction columns. [Browser and CSV validation report](../reports/stage3/browser_validation.json)
- The backend readiness check rejected a wrong model digest before loading the pickle. Process health stayed available while readiness and scoring returned HTTP 503. The built Python wheel contained the current API and HTML page.

### Run the service and HTTP checks

Start the pinned model server from the project root and open `http://127.0.0.1:8000/` in the browser. The interactive API documentation runs at `/docs`.

```powershell
& ./.venv/Scripts/python.exe -B -m uvicorn fraud_detection.api:app --host 127.0.0.1 --port 8000
```

Run the HTTP validation in a second terminal.

```powershell
& ./.venv/Scripts/python.exe -B scripts/check_stage3.py --base-url http://127.0.0.1:8000
```

The CSV page now reads files incrementally and submits up to the model's configured batch size per request. It assembles one scored download with the original columns and row order. The updated page logic scored the 11.9 MB, 20,000-row synthetic baseline against the live FastAPI server in 20 requests. The download preserved every source row and label. Chunk-boundary parsing and a simulated model change between batches also passed validation.

## Stage 4 Kafka streaming (hours 7–12)

### Changes

- Added the `transactions`, `labels`, and `predictions` topics with one partition and one replica each. Every Kafka key is `replay_id:synthetic_row_id`. A transaction carries its scenario, original metadata batch and sequence, emission timestamp, and 30 named predictors. Labels carry the same identity and `Class` on their own topic.
- Added a bounded replay command that verifies the input bundle hashes and publishes baseline, strong feature drift, and gradual drift in metadata order. The default cap is 100 submitted transactions per second. A per-batch row cap enables short runs that cover all five gradual batches. The producer records acknowledgments for both topics.
- Added the scoring consumer. It sends only the predictors to the Stage 3 `/predict` endpoint, checks the configured model version and threshold, and publishes the prediction, original features, and HTTP scoring latency. It commits the input offset after Kafka acknowledges the prediction or SQLite records a permanent rejection.
- Added the monitoring consumer and durable SQLite `predictions`, `labels`, and `rejections` tables under `.runtime/streaming/events.db`. The `joined_predictions` view supports either arrival order. Predictions are deduplicated by replay, event, and model version. Kafka can redeliver records after a failure, while duplicate deliveries leave persisted counts stable. [Confluent Python client documentation](https://docs.confluent.io/platform/current/clients/confluent-kafka-python/html/index.html)

### Validation evidence

- Verified the input order and provenance of all 60,000 prepared rows. The live short replay acknowledged 21 transactions and 21 labels, comprising 3 baseline, 3 strong-drift, and 15 gradual-drift rows across all five gradual batches. All 21 scores persisted in source order and joined to their labels. Sampled scores and decisions agreed with direct Stage 3 API calls.
- The simulated API outage left one transaction uncommitted and produced no prediction. Restarting the scorer processed that record. Two recovery events confirmed both label arrival orders. The monitor received one duplicate prediction and one duplicate label, with no increase in unique counts.
- Both invalid records were saved as durable rejections. After the backlog drained, both consumers restarted, committed no new offsets, and preserved zero lag across all three topics. Reopening SQLite verified all 23 unique predictions, 23 joined labels, and both rejections. [Stage 4 integration report](../reports/stage4/integration.json)
- The live Stages 1–4 walkthrough captured the browser scoring results, the saved MLflow runs, and a fresh Kafka replay under its own ID. [Live demo report](../reports/demo/demo-stages-1-4-bea162ca1fea.json)

### Run locally

Start the Kafka broker and the Stage 3 FastAPI server. Run the remaining commands from the project root.

```powershell
docker compose up -d --wait kafka
& ./.venv/Scripts/python.exe -B -m fraud_detection.stream_kafka
```

Start each consumer in its own terminal.

```powershell
& ./.venv/Scripts/python.exe -B -m fraud_detection.scoring_consumer
& ./.venv/Scripts/python.exe -B -m fraud_detection.monitoring_consumer
```

Run the producer for the short demonstration.

```powershell
& ./.venv/Scripts/python.exe -B -m fraud_detection.replay --rows-per-batch 3 --rate 100
```

Run `& ./.venv/Scripts/python.exe -B scripts/check_stage4.py` with Kafka and FastAPI running and the two consumer terminals stopped. The checker starts and restarts the configured groups itself and writes the integration report. The full-scenario replay is scheduled for Stage 7.

## Stage 5 Drift and performance (hours 12–15)

- `monitoring.py` reads one acknowledged replay from SQLite, verifies the frozen model and real reference, then reports on each scenario and each 5,000-row window. Short final windows include their actual size.
- `monitoring_metrics.py` measures empirical KS distance for `V1`–`V28` and `Amount`, with an alert when any distance exceeds `0.05`. It reports Time and fraud-score drift separately, along with alert rate, label coverage, confusion counts, and performance on joined labels. Windows with fewer than five labeled frauds or incomplete labels carry a warning. Undefined metrics stay `null` with a reason.
- One MLflow run per scenario records the window steps, scenario metrics, replay receipt, hashes and baseline comparisons. A repeated calculation with the same inputs reuses the completed MLflow runs. FastAPI serves the latest ten windows from the published summary.

The bounded Kafka replay joined all 6,001 labels with zero final lag. Baseline had no feature drift alert. Strong and gradual drift both alerted. The strong sample contained no frauds, so recall and AP were undefined. The gradual sample contained one fraud, so its metrics are provisional. [Replay receipt](../reports/stage5/replay.json), [Monitoring report](../reports/stage5/stage5-1162500240eb.json)

Verified a 5,000-row window, a one-row remainder, two 500-row partial windows, and the full-scenario calculation on a small fixture. The four live windows reached the UI endpoint. Rerunning the same receipt reused all three MLflow runs. The full 20,000-row scenario replays are scheduled for Stage 7.

With MLflow running, pass the JSON receipt from a drained replay to the monitoring command.

```powershell
& ./.venv/Scripts/python.exe -B -m fraud_detection.monitoring reports/stage5/replay.json
```

## Stage 6 Deployment and CI/CD (hours 15–18)

- The GitHub Actions workflow uses the source, tests and deployment configuration. Docker Compose is the local deployment target. The Python environment, datasets, artifacts and runtime state stay in the project workspace. CI builds its own tiny synthetic model fixture.
- The deployment command selects one local image and one model bundle. It checks the running image ID, model version and a small Kafka replay, then records the pair for rollback. The separate demo stack uses ports 8100 for scoring, 5100 for MLflow and 9094 for Kafka.

Six tests passed and both Docker images built. The live Kafka test verified both label arrival orders, duplicate delivery, consumer restart, and a drift alert for the shifted fixture. Rollback restored the original Stage 2 model and image IDs. The MLflow marker and joined SQLite rows survived. MLflow has a longer startup window for cold starts, and the integration test reads SQLite inside the monitor container on Docker Desktop. [Deployment report](../reports/stage6/deployment.json)

The first GitHub Actions run for `635eed6` failed during Compose startup. Kafka exited with code 1 because its non-root user could not write KRaft metadata to the bind-mounted data directory. The stop step ran afterward as cleanup. CI now creates the directory and gives Kafka's user ownership before starting Compose. In an isolated Kafka 4.1.2 container, `appuser` could not write to a root-owned mount and successfully created `meta.properties` after the ownership change. The workflow and Compose configuration checks and all six unit tests passed locally. [First CI run](https://github.com/Hemanth9835/credit-card-fraud-detection/actions/runs/45241455314) · [Workflow](../.github/workflows/ci.yml)

GitHub Actions run #2 passed for commit `3ddf8ff`, including the application image build, Compose startup, and Kafka replay, restart and drift checks. [Passing CI run](https://github.com/Hemanth9835/credit-card-fraud-detection/actions/runs/45244161149)

```powershell
& ./.venv/Scripts/python.exe -B -m unittest discover -s tests -v
docker build -t fraud-detection:stage6-a --build-arg RELEASE_VERSION=stage6-a .
& ./.venv/Scripts/python.exe -B scripts/deploy.py deploy --image fraud-detection:stage6-a --release artifacts/releases/stage2-c8eec4be2f9f
```

After deploying a second pair, `& ./.venv/Scripts/python.exe -B scripts/deploy.py rollback` restores the previous one.

## Stage 7 Integration and demonstration (hours 18–21)

Replay `stage7-8771a9153a11` sent 20,000 transactions per scenario in baseline, strong feature drift and gradual drift order. Kafka acknowledged 60,000 transactions and 60,000 labels in 710 seconds at a 100 transactions/second cap. SQLite recorded 60,000 unique scores and joined all 60,000 labels. All three topics drained to zero lag, with zero rejections, pending joins or extra prediction messages. [Reconciliation](../reports/stage7/reconciliation.json)

The per-record commits caused a backlog on Docker Desktop. The workers resumed from their committed offsets using batches of up to 64. The scorer preserves event order and waits for Kafka acknowledgments before committing input offsets. The monitor commits each batch to SQLite with full synchronization before advancing offsets. Batch scores matched single-request scores within `1e-12` on 64 synthetic rows and all six unit tests passed. The scoring API remained on `fraud-detection:stage6-a` with model `stage2-c8eec4be2f9f` and threshold `0.05610253664753913`. The temporary batch workers used `fraud-detection:stage7-batch` (`sha256:a9b95bc605b88234d91c02a53ffa9369a040595bb382b8128394cf6766e3fc2a`). The regular demo services resumed after the replay drained. Kafka's Java health probe timed out intermittently during local validation.

| Scenario | Maximum feature KS | Drift alert | Precision | Recall | Average precision | Alert rate |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Baseline | 0.0223 | No | 76.32% | 82.86% | 0.7475 | 0.190% |
| Strong feature drift | 0.4424 | Yes | 40.51% | 91.43% | 0.7169 | 0.395% |
| Gradual drift | 0.2180 | Yes | 53.70% | 82.86% | 0.7321 | 0.270% |

Each synthetic scenario had 35 frauds with full label coverage and four 5,000-row windows. Strong drift increased both recall and false alerts, while gradual drift left recall unchanged and also increased false alerts. The dashboard served the latest ten windows. The walkthrough verified lineage from the original data and training runs through FastAPI predictions and all three MLflow monitoring runs and their artifacts. [Monitoring report](../reports/stage7/monitoring.json) · [Demo evidence](../reports/stage7/demo.json) · [Demo commands](../README.md)

### MLflow scoring traces

Installed the project-local MLflow trace instrumentation skill and added a `fraud.score` span used by both scoring endpoints. It records model version, counts, duration and status. One synthetic `/predict` request produced trace `tr-940e52cc0be3630f535979b0303a328b`, retrieved from existing experiment `2` with one successful span and count-only inputs and outputs. All six unit tests passed. [Tracing setup](../README.md#trace-scoring-requests)

The live Compose demo deployed `fraud-detection:stage7-traced` with the same model. The startup script now waits for Kafka to recover saved logs before starting dependent services, and the Kafka topic probe has a 30-second timeout. The deployment smoke test passed. Replay `demo-3be49d66b7c9` scored and joined 21 transactions with zero rejections or final lag. The three-row CSV sample flagged one row, and its `fraud.score` trace `tr-dc0c10121310a078e92d790b35385b79` was verified in experiment `2`. The saved Stage 7 monitoring snapshot matched its pre-deployment checksum. [Demo commands](../README.md#trace-scoring-requests)

The MLflow launcher now honors `MLFLOW_SERVER_ENABLE_JOB_EXECUTION`. The local Compose demo opts in to on-demand jobs using MLflow's single-server executor. A local response-length scorer completed on the existing experiment `2` demo trace as job `cf43ac09-1288-4cde-b944-356cdbccc639`. The check used the saved synthetic trace and made no provider call. [Startup commands](../README.md#trace-scoring-requests)

## Stage 8 Buffer and handover (hours 21–24)

Pending.
