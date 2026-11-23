# Credit Card Fraud Detection 24 Hour Kafka Project Plan

Deliver this complete demonstration within 24 hours:

**Original data in batch → MLflow experiments → selected model.pkl → FastAPI → Kafka synthetic replay → drift and labeled performance → tested container release.**

Use the companion `docs/PROJECT_CHECKLIST.md` to track stages and subtasks. Check a task only after its completion evidence exists.

Kafka streaming is mandatory. Preserve the original CSV, reuse the existing partitions/scenarios, and keep model search and UI work small. This plan replaces the earlier 24-hour scope; it does not start services or training.

## Mandatory components

| Component | Minimum deliverable |
| --- | --- |
| Data pipeline | Validate 30 numeric predictors; keep Class/provenance separate; train/validate within the generation pool; reserve real holdout for final evaluation |
| Model and MLflow | Two bounded experiments; log configuration, data identity, precision/recall/AP, latency and artifacts; export a selected version |
| model.pkl | Exact fitted preprocessing/model pipeline, fixed threshold, feature order and identity; verified reload parity |
| FastAPI and basic UI | Single/batch prediction, health, model info and latest streaming/monitoring results; one simple HTML page |
| Kafka replay | One broker, producer, scoring consumer and monitoring consumer using the existing synthetic data |
| Drift and performance | Windowed feature/score drift, label joins and scenario-level model-quality comparisons logged to MLflow |
| CI/CD and deployment | Compose stack, automated tests/image build, Kafka integration replay and repeatable deploy/rollback commands |

## Streaming architecture

```mermaid
flowchart LR
    D[Synthetic CSV and metadata] --> P[Replay producer]
    P --> T[transactions topic]
    P --> L[labels topic]
    T --> S[Scoring consumer]
    S --> A[FastAPI with model.pkl]
    A --> S
    S --> R[predictions topic]
    R --> M[Monitoring consumer]
    L --> M
    M --> DB[SQLite results and window state]
    M --> F[MLflow monitoring runs and reports]
    DB --> U[Basic UI via FastAPI]
```

Use one local Kafka broker in KRaft mode with one partition per topic for the demo. Pin a tested official Docker image and compatible Python client; verify broker/client connectivity during the first two hours. [Apache Kafka Docker guidance](https://github.com/apache/kafka/blob/trunk/docs/getting-started/docker.md)

Compose runs Kafka, MLflow, FastAPI, scorer and monitor. The producer is a bounded replay command. Persist Kafka logs, MLflow SQL/artifacts and monitoring state through volumes.

### Event contract

| Topic | Payload and purpose |
| --- | --- |
| transactions | event_id, replay_id, emitted_at, scenario, batch_id, sequence number and the 30 named features |
| labels | event_id, replay_id and Class, kept outside inference |
| predictions | IDs, scenario/batch, original features, fraud score, decision, threshold, model version and scoring latency |

Build event_id from replay_id and synthetic_row_id, not source_row_id: synthetic parents are reused. The scoring consumer sends only the 30 features to the same FastAPI inference path used by the UI. The monitor joins labels after scoring; labels may arrive before or after predictions. Ground truth and scenario metadata must never enter the predictor matrix.

Commit input offsets after successful processing/output acknowledgment or durable rejection recording. Deduplicate persisted predictions and metrics by replay/event/model identity so retries do not inflate counts. Retain consumer groups and offsets for restart tests. No exactly-once guarantee is claimed.

## Replay and monitoring demonstration

1. Replay baseline, strong_feature_drift and gradual_drift in that order. Preserve metadata sequence/batch order; do not sort by the dataset's Time field or randomly mix scenarios. Give each replay a unique ID.
2. Use a configurable rate, initially targeting 100 transactions/second subject to measured capacity. Start with a short connectivity replay, then stream the existing complete 20,000-row scenarios. Report produced, unique scored, labeled and rejected counts, pending joins and consumer lag; allow the pipeline to drain.
3. Freeze the model, decision threshold and real reference.csv for the entire comparison. Never mix monitoring windows across replay, scenario or model versions.
4. Compute feature drift every 5,000 records, with an explicit empirical KS-distance threshold of 0.05 for V1–V28 and Amount. Track score distribution and alert rate as well. Treat Time separately because it represents elapsed source time, not the replay clock. Save partial-window sizes explicitly.
5. Compute TP/FP/FN/TN, precision, recall, F1, average precision and ROC-AUC from joined labels and scores. Save support counts and label coverage. Undefined metrics are null with an explanation, not artificial zeros.
6. Log window metrics to MLflow by processing step, and final summaries per completed scenario/model version. Add drift tables, performance comparisons, replay configuration and reference/model hashes as artifacts.

The baseline, strong and gradual scenarios each contain only 35 frauds per 20,000 transactions; gradual batches contain seven each. Use window metrics as provisional diagnostics and complete-scenario metrics for the main performance comparison. Flag windows with insufficient fraud support or incomplete label joins. Report the observed change from baseline, including unchanged or improved performance; do not require or fabricate a decline.

Synthetic labels are inherited simulation assumptions. These results demonstrate model behavior under controlled feature shifts, not proven real-world concept drift. The optional fraud_rate_drift replay changes prevalence to 1%, so annotate its precision/AP comparison separately.

## Limited model work

Start with scaled Logistic Regression, then one capped Random Forest comparison on identical real-data partitions. Use at most five minutes per fit and fifteen minutes total fitting time; log and skip timeouts. If only one family completes, a second quick configuration can provide another tracked experiment, but describe the comparison accurately.

Choose the threshold on validation data. Rank candidates meeting the agreed detection/latency requirements by validation average precision; prefer speed within an absolute AP difference of 0.01. Record quality, latency, training duration and artifact size. Evaluate the frozen candidate once on real holdout and export that same fitted bundle. Keep synthetic streams out of model selection and holdout quality claims.

Use no broad tuning, full notebook rerun or LightGBM repair. The current native LightGBM failure remains deferred. MLflow should distinguish real model-selection runs, synthetic replay runs and CI smoke runs.

## CI/CD checks

A code pull request runs schema, feature-order, label-separation, pickle-parity and API tests, then builds the images. A small Kafka integration replay checks transaction → API score → prediction → label join → monitoring output, duplicate handling and consumer restart behavior.

Use a deterministic small baseline/shift fixture pair for CI drift assertions; the main demonstration uses the frozen real reference. An expected alert on the intentional shift is a successful test. CI must not assert that synthetic drift necessarily reduces recall or retrain the full model on every commit.

The release script starts pinned images/model bundles through Compose and checks health plus a tiny streaming replay. Rollback restores the preceding image/artifact pair. Use GitHub Actions for actual CI where repository access exists; otherwise mark remote execution unverified. Local scripted deployment is the required target. Automatic remote CD requires an already configured host and credentials and must not be claimed from a local script alone.

Streaming arrivals drive scoring/monitoring; code or selected model releases drive CI/CD. A drift alert creates a review/retraining recommendation, not an automatic production replacement.

## Revised 24 Hour schedule

| Hours | Work | Exit evidence |
| --- | --- | --- |
| 0–2 | Environment, MLflow, data checks and Kafka broker/client startup | Imports, broker connectivity and persistent tracking work |
| 2–5 | Bounded experiments, threshold, holdout evaluation and pickle | Selected artifact and traceable MLflow results |
| 5–7 | FastAPI and minimal HTML interface | UI/API predictions and model identity agree |
| 7–12 | Producer, scorer, topics, IDs, label join and restart handling | Short replay reaches scored/labeled results without duplicate counts |
| 12–15 | Windowed drift/performance and MLflow monitoring logs | Baseline/shift tables with support, coverage and version identity |
| 15–18 | Compose integration, tests and CI/CD scripts | Image build, Kafka integration check and health/deploy checks |
| 18–21 | Complete bounded scenario replays, fixes, README and demo evidence | Reproducible streaming comparison and presentation walkthrough |
| 21–24 | Failure buffer | Fix blockers and rehearse; add no new features |

## Cuts that protect the deadline

Keep one HTML page with upload/prediction and a small monitoring-results table. Defer Streamlit/React, UI polish, extra model families, multi-broker Kafka, Schema Registry, Kafka Connect, Kubernetes, Spark/Flink, Airflow, Grafana, new cloud setup, advanced authentication and automatic retraining. Mild/fraud-rate replay and simulated label delays are optional only after the mandatory flow works.

## Completion checklist

- [ ] Real-data experiments and selected model.pkl are traceable in MLflow.
- [ ] FastAPI and UI use the same fitted pipeline and threshold.
- [ ] Kafka streams the existing baseline, strong and gradual scenarios in order.
- [ ] Feature payloads exclude Class and provenance; labels join by event identity.
- [ ] Unique produced/scored/labeled counts reconcile after replay drains.
- [ ] Drift and per-scenario performance reports include support and label coverage.
- [ ] Duplicate/restart checks preserve monitoring counts.
- [ ] Docker stack starts; tests/build and deployment status are evidenced honestly.
- [ ] Deploy/rollback commands, actual results and a short demo are documented.
