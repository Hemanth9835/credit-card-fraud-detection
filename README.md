# Credit card fraud detection

This project trains a fraud classifier on real transactions, tracks experiments in MLflow, and serves the selected model through FastAPI. Kafka replays synthetic transactions, the scorer calls the API, and the monitor joins predictions to labels in SQLite. Monitoring compares each scenario with the same real reference data.

## Start the demo stack

Run these commands from the project root in PowerShell with Docker Desktop, `uv`, and Python 3.11 available. Use the prepared bundle in `data/creditcard_synthetic_v1` and the selected model in `artifacts/releases/stage2-c8eec4be2f9f`. Both are local project inputs. See the [project log](docs/PROJECT_UPDATES.md) for data preparation and training.

```powershell
$env:UV_CACHE_DIR = Join-Path $PWD '.runtime/uv-cache'
$env:UV_PYTHON_DOWNLOADS = 'never'
uv sync --locked --python 3.11
if ($LASTEXITCODE -ne 0) { throw 'Dependency sync failed.' }
$python = './.venv/Scripts/python.exe'
```

If these images are missing, pull Kafka and build the application once.

```powershell
docker pull apache/kafka:4.1.2
docker build -t fraud-detection:stage7-batch --build-arg RELEASE_VERSION=stage7-batch .
```

Deploy the image and selected model. The command waits for Kafka to recover its saved logs before starting the dependent services. It confirms the active release and scores one Kafka transaction as a connectivity check. A cold start after a full replay can take several minutes.

```powershell
& $python -B scripts/deploy.py deploy --image fraud-detection:stage7-batch --release artifacts/releases/stage2-c8eec4be2f9f
if ($LASTEXITCODE -ne 0) { throw 'Deployment failed.' }
docker compose -p fraud-stage6 ps
Invoke-RestMethod http://127.0.0.1:8100/model-info
```

Open the [scoring page](http://127.0.0.1:8100/) and [MLflow](http://127.0.0.1:5100/). Kafka listens on `127.0.0.1:9094`.

## Replay and reconcile

Let earlier processing finish before starting the comparison and leave other producers idle until reconciliation completes. Use one fresh replay ID. The producer sends 20,000 rows each from `baseline`, `strong_feature_drift`, and `gradual_drift` in that order. The cap of 100 submissions per second gives roughly ten minutes of publishing. Scoring and label joins can take longer, and reconciliation waits for measured consumer lag to reach zero. Keep the same model deployed until monitoring finishes.

Both consumers work in batches of up to 64 records. The scorer keeps transaction order when it calls the frozen model and commits Kafka offsets after prediction acknowledgments or durable rejection writes. The monitor commits its offsets after the SQLite batch is saved.

```powershell
$work = '.runtime/stage7'
$state = '.runtime/deployments/fraud-stage6'
$broker = '127.0.0.1:9094'
$id = 'stage7-' + [guid]::NewGuid().ToString('N').Substring(0, 12)
$before = Join-Path $work "$id-before.json"
$receipt = Join-Path $work "$id-replay.json"
$counts = Join-Path $work "$id-reconciliation.json"
New-Item -ItemType Directory -Force -Path $work -ErrorAction Stop | Out-Null

& $python -B -m scripts.stage7_report --bootstrap-servers $broker offsets --output $before
if ($LASTEXITCODE -ne 0) { throw 'Could not capture initial Kafka offsets.' }
$offsets = Get-Content -LiteralPath $before -Raw | ConvertFrom-Json
if ($offsets.transactions.lag -ne 0 -or $offsets.labels.lag -ne 0 -or $offsets.predictions.lag -ne 0) {
    throw 'Wait for the scorer and monitor to finish earlier events.'
}
& $python -B -m fraud_detection.replay --bootstrap-servers $broker --rate 100 --replay-id $id | Set-Content -Encoding ascii $receipt -ErrorAction Stop
if ($LASTEXITCODE -ne 0) { throw "Replay failed. See $receipt." }
& $python -B -m scripts.stage7_report --bootstrap-servers $broker reconcile --receipt $receipt --before $before --compose-project fraud-stage6 --deployment "$state/release.json" --output $counts
if ($LASTEXITCODE -ne 0) { throw 'Replay reconciliation failed.' }
```

The reconciliation report records acknowledged transactions, unique scores, joined labels, rejected records, pending joins, and final consumer lag. For a short live walkthrough, add `--rows-per-batch 3` to the replay command to send 21 transactions.

## Compare drift and performance

Run the monitoring command in the monitor container so it reads the same SQLite database and updates the scoring page. For a full replay, it saves four 5,000-row windows per scenario, three scenario summaries, and their MLflow run IDs.

```powershell
Copy-Item -LiteralPath $receipt -Destination "$state/reports/" -ErrorAction Stop
docker compose -p fraud-stage6 exec -T monitor python -B -m fraud_detection.monitoring "reports/$id-replay.json"
if ($LASTEXITCODE -ne 0) { throw 'Monitoring failed.' }
Get-Content "$state/reports/stage5/$id.json" -Raw | ConvertFrom-Json | Select-Object lineage
Invoke-RestMethod http://127.0.0.1:8100/monitoring/latest
```

In MLflow, open `stage5-replay-monitoring` and filter for the replay ID. Compare precision, recall, average precision, and alert rate against baseline. Feature drift is flagged when the empirical KS distance exceeds `0.05` for any monitored predictor. The scores and labels describe controlled synthetic scenarios, and each scenario contains 35 fraud cases.

## Walk through the demo

1. Show the frozen model and threshold in the model details on the scoring page. Select a CSV, score it, and download the results. The page reads larger CSVs incrementally, sends up to 1,000 rows per scoring request, and returns one file in the original row order.
2. Trace a Kafka transaction from replay through the API score to its separate label join. Show the reconciled totals and drained offsets.
3. Refresh the scoring page's monitoring table, then open the scenario runs in MLflow. Show the saved report for all twelve windows and the complete-scenario comparison.
4. Explain how CI checks startup and Kafka integration and how the deployment script identifies an exact image and model pair. [Project checklist](docs/PROJECT_CHECKLIST.md)

The original training tracker is separate from the demo tracker. With the original MLflow state present, start it in another terminal with `& ./.venv/Scripts/python.exe -B scripts/mlflow_foundation.py server` and open [the training tracker](http://127.0.0.1:5000/).

The Stage 7 evidence includes the [reconciled counts](reports/stage7/reconciliation.json), [scenario and window report](reports/stage7/monitoring.json), and [demo verification](reports/stage7/demo.json).

## Trace scoring requests

The host API uses [the serving config](configs/stage3.toml) to send scoring traces to existing MLflow experiment `2`. Open the **Traces** tab and look for `fraud.score`. Each span records the model version, row counts, timing, and status. [MLflow experiment 2](http://127.0.0.1:5100/#/experiments/2/overview?workflowType=genai)

To run the Compose demo with tracing and on-demand MLflow jobs, build and deploy this image from the project root. The API reaches the tracker at `http://mlflow:5000` inside Compose. The host browser uses port `5100`.

```powershell
$env:FRAUD_TRACE_EXPERIMENT_ID = '2'
$env:MLFLOW_SERVER_ENABLE_JOB_EXECUTION = 'true'
docker build -t fraud-detection:stage7-jobs --build-arg RELEASE_VERSION=stage7-jobs .
if ($LASTEXITCODE -ne 0) { throw 'Demo image build failed.' }
& $python -B scripts/deploy.py deploy --image fraud-detection:stage7-jobs --release artifacts/releases/stage2-c8eec4be2f9f
if ($LASTEXITCODE -ne 0) { throw 'Demo deployment failed.' }
```

## Roll back

After the replay and monitoring finish, run the command below if a previous release pair is recorded. SQLite, Kafka, and MLflow state remain available across the change.

```powershell
& $python -B scripts/deploy.py rollback
Invoke-RestMethod http://127.0.0.1:8100/model-info
```

The [deployment report](reports/stage6/deployment.json) records the earlier rollback test. Redeploy the selected Stage 2 release before starting a new full comparison.
