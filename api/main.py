import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import joblib
import pandas as pd
import traceback
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from pydantic import BaseModel

import config
from monitoring.metrics_tracker import get_latest, get_all
from pipeline.retrainer import retrain
from pipeline.scheduler import start as start_scheduler, stop as stop_scheduler, run_drift_check
from data.generate_data import generate_all


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Starting up...")
    try:
        if not os.path.exists(config.REFERENCE_DATA_PATH):
            print("Generating data...")
            generate_all()
        if not os.path.exists(config.MODEL_PATH):
            print("Training initial model...")
            from model.train import train as train_model
            train_model()
        start_scheduler()
    except Exception as e:
        print(f"Startup error: {e}")
        traceback.print_exc()
    yield
    stop_scheduler()


app = FastAPI(title="ML Drift Monitor", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)


class PredictRequest(BaseModel):
    tenure:             int
    monthly_charges:    float
    total_charges:      float
    num_products:       int
    support_calls:      int
    satisfaction_score: int
    contract_type:      int
    payment_method:     int


def _load_model():
    if not os.path.exists(config.MODEL_PATH):
        raise HTTPException(status_code=503, detail="Model not ready")
    return joblib.load(config.MODEL_PATH)


@app.get("/", response_class=HTMLResponse)
async def dashboard():
    html_path = os.path.join(os.path.dirname(__file__), "..", "dashboard", "index.html")
    try:
        with open(html_path, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read(), media_type="text/html; charset=utf-8")
    except FileNotFoundError:
        return HTMLResponse(content="<h1>Dashboard not found</h1>", status_code=404)


@app.post("/predict")
async def predict(req: PredictRequest):
    try:
        model = _load_model()
        row   = pd.DataFrame([req.model_dump()])
        proba = float(model.predict_proba(row)[0][1])
        pred  = int(proba >= 0.5)
        return {
            "churn_probability": round(proba, 4),
            "prediction":        pred,
            "label":             "CHURN" if pred else "STAY",
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/drift/check")
async def drift_check_now():
    try:
        report = run_drift_check()
        return report
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/drift/report")
async def drift_report():
    try:
        records = get_latest(50)
        drift_records = [r for r in records if r.get("event") == "drift_check"]
        if not drift_records:
            return {"message": "No drift checks run yet", "feature_details": []}
        return drift_records[-1]
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/metrics")
async def metrics(n: int = 20):
    try:
        return get_latest(n)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/metrics/summary")
async def metrics_summary():
    try:
        all_records  = get_all()
        drift_checks = [r for r in all_records if r.get("event") == "drift_check"]
        retrains     = [r for r in all_records if r.get("event") == "retrain"]

        drift_detected_count = sum(
            1 for r in drift_checks
            if r.get("report", {}).get("overall_drifted", False)
        )
        latest_metrics     = retrains[-1].get("metrics", {}) if retrains else {}
        latest_drift_score = drift_checks[-1].get("report", {}).get("drift_score", 0.0) if drift_checks else 0.0

        return {
            "total_drift_checks":   len(drift_checks),
            "drift_detected_count": drift_detected_count,
            "total_retrains":       len(retrains),
            "latest_drift_score":   latest_drift_score,
            "latest_model_metrics": latest_metrics,
            "history": [
                {
                    "timestamp":   r["timestamp"],
                    "drift_score": r.get("report", {}).get("drift_score", 0),
                    "drifted":     r.get("report", {}).get("overall_drifted", False),
                }
                for r in drift_checks[-20:]
            ],
        }
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/retrain")
async def manual_retrain():
    try:
        result = retrain(trigger="manual-api")
        return {"status": "retrained", "metrics": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
async def health():
    return {
        "status":      "healthy" if os.path.exists(config.MODEL_PATH) else "degraded",
        "model_ready": os.path.exists(config.MODEL_PATH),
        "data_ready":  os.path.exists(config.REFERENCE_DATA_PATH),
    }
