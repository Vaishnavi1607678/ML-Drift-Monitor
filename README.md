# ML Drift Monitor

Real-time ML model drift detection, auto-retraining, Slack alerts, and live dashboard.

## Setup (one time)

```
pip install -r requirements.txt
```

## Run

Open TWO terminal windows, both inside this folder:

Terminal 1 - MLflow:
```
mlflow server --host 127.0.0.1 --port 5000
```

Terminal 2 - App:
```
uvicorn api.main:app --host 127.0.0.1 --port 8000
```

## Open in browser

- Dashboard:  http://127.0.0.1:8000
- MLflow UI:  http://127.0.0.1:5000

## First use

1. Open http://127.0.0.1:8000
2. Click "Run Check" - this trains the model and runs drift detection
3. All metrics, charts, and feature bars will populate

## API Endpoints

| Method | URL              | Description           |
|--------|------------------|-----------------------|
| GET    | /                | Dashboard             |
| GET    | /drift/check     | Run drift check now   |
| GET    | /drift/report    | Latest drift report   |
| GET    | /metrics/summary | KPIs + history        |
| POST   | /predict         | Single inference      |
| POST   | /retrain         | Manual retrain        |
| GET    | /health          | Health check          |

## Optional: Slack alerts

Create a file called `.env` in this folder:
```
SLACK_WEBHOOK_URL=https://hooks.slack.com/services/YOUR/WEBHOOK/URL
```
