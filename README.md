# Credit card fraud detection

This project trains a fraud classifier on real transactions, tracks experiments in MLflow, and serves the selected model through FastAPI. Kafka replays synthetic transactions, the scorer calls the API, and the monitor joins predictions to labels in SQLite. Monitoring compares each scenario with the same real reference data.
