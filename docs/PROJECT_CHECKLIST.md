# Credit Card Fraud Detection 24 Hour Checklist

**Flow:** Original data in batch → train/validate/test → MLflow → model.pkl → FastAPI/UI → Kafka synthetic replay → drift/performance monitoring → tested release.

Implementation tasks below start unchecked. Check them only after the stated evidence exists. Hours are elapsed from implementation start.

## Existing inputs and decisions

- [x] Original dataset is readable and its 30 predictors plus Class are identified.
- [x] Synthetic scenarios, source partitions, reference, holdout and saved validation evidence are available.
- [x] Notebook execution fixes and partial verification report are saved.
- [x] The 24-hour scope includes Kafka, batch model development, MLflow, CI/CD and drift/performance monitoring.

These checks record earlier evidence, not completed application implementation or full notebook validation.

## Stage 1 Foundation hours 0 to 2

- [x] Create the project structure, configuration and pinned environment.
- [x] Validate feature schema, provenance and real train/validation/holdout separation.
- [x] Start persistent MLflow; verify one test run and artifact.
- [x] Start single-node Kafka; verify topic creation and a producer/consumer round trip.

**Exit:** dependencies, data contract, MLflow and Kafka connectivity work.

## Stage 2 Batch training and model export hours 2 to 5

- [x] Build shared validation and fitted preprocessing/model pipelines.
- [x] Run two bounded experiments on identical real-data splits; record any timeouts.
- [x] Log parameters, data identity, AP, precision, recall, ROC-AUC and speed in MLflow.
- [x] Select model and threshold using validation data; evaluate the frozen choice once on real holdout.
- [x] Export model.pkl and metadata; verify fresh-process reload scores and decisions.

**Exit:** a traceable, tested model bundle exists. Synthetic streams have not entered model selection or holdout metrics.

## Stage 3 FastAPI and UI hours 5 to 7

- [x] Load the selected bundle once; expose health and model information.
- [x] Implement validated single and bounded batch prediction.
- [x] Serve one HTML upload/results page with scored CSV download and monitoring summary.
- [x] Verify feature ordering, invalid-input handling and consistent API/UI predictions.

**Exit:** a user receives scores, decisions, threshold and model version through the UI.

## Stage 4 Kafka streaming hours 7 to 12

- [x] Define transactions, predictions and labels topics and event schemas.
- [x] Replay existing baseline, strong and gradual scenarios with unique replay/event IDs and controlled rate.
- [x] Keep Class/provenance out of model inputs; score transactions through FastAPI.
- [x] Publish scores, decisions, model version, features and latency for monitoring.
- [x] Verify offsets, durable results, duplicate handling and consumer restart behavior.

**Exit:** a short replay reaches unique scored events and recoverable label joins.

## Stage 5 Drift and performance hours 12 to 15

- [x] Join predictions and labels by replay/event ID, preserving prediction-time model version.
- [x] Freeze reference, model and threshold; keep scenario/model windows separate.
- [x] Calculate feature/score drift and windowed confusion counts with support and label coverage.
- [x] Produce complete-scenario precision, recall, F1, AP and ROC-AUC; flag insufficient/undefined results.
- [x] Log monitoring results and reports in MLflow and expose the latest summary in the UI.

**Exit:** baseline versus shifted-data behavior is measured. Report actual performance changes without assuming degradation.

## Stage 6 Deployment and CI/CD hours 15 to 18

- [x] Start the complete stack through Docker Compose with persistent storage and health checks.
- [x] Add schema, label-separation, feature-order, pickle and API tests.
- [x] Add a small Kafka replay test covering joins, duplicates and expected drift alerts.
- [x] Verify a passing GitHub Actions run for commit `3ddf8ff`. [Project CI run #2](https://github.com/Hemanth9835/credit-card-fraud-detection/actions/runs/45244161149)
- [x] Test versioned deployment and rollback of the image/model pair.

**Exit:** checks pass and deployment is repeatable. Routine CI does not perform full-data retraining.

## Stage 7 Integration and demonstration hours 18 to 21

- [x] Run 20,000 rows each for baseline, strong drift and gradual drift in source order.
- [x] Reconcile 60,000 acknowledged transactions, unique scores and joined labels with zero rejections, pending joins and final Kafka lag. [Reconciliation](../reports/stage7/reconciliation.json)
- [x] Save the scenario comparison, twelve drift windows, MLflow run IDs and frozen model identity. [Monitoring report](../reports/stage7/monitoring.json)
- [x] Write startup, replay, monitoring and rollback commands. [README](../README.md)
- [x] Rehearse the data, training, model, scoring, replay and monitoring walkthrough. [Demo evidence](../reports/stage7/demo.json)

**Exit:** the project can be demonstrated from startup through streaming predictions and monitored results.

## Stage 8 Buffer and handover hours 21 to 24

- [ ] Fix remaining critical blockers and rerun affected checks.
- [ ] Verify clean restart, artifact availability and persisted results.
- [ ] Record actual metrics, limitations and any unexecuted checks.
- [ ] Confirm all mandatory exits; freeze scope and prepare the final walkthrough.

**Exit:** working demonstration and clear evidence; no new features added during the buffer.

## Scope controls

- Original data supports batch training/testing; synthetic data supports streaming tests and monitoring.
- Code/model releases trigger CI/CD; incoming events trigger scoring and monitoring.
- Keep one broker, one HTML page and a small model comparison.
- Defer cloud setup, extra model families, LightGBM repair and automatic retraining.
- Synthetic labels demonstrate controlled scenario performance, not established real-world concept drift.
