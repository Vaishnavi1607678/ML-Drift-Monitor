import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import shutil
import pandas as pd
from datetime import datetime, timezone

import config
from model.train import train
from monitoring.metrics_tracker import append_record
from alerts.notifier import alert_retrain


def retrain(trigger="manual"):
    print(f"Retraining triggered: {trigger}")

    # Combine reference + current data
    combined_path = os.path.join(config.DATA_DIR, "_combined.csv")
    try:
        ref = pd.read_csv(config.REFERENCE_DATA_PATH)
        cur = pd.read_csv(config.CURRENT_DATA_PATH)
        combined = pd.concat([ref, cur], ignore_index=True)
        combined.to_csv(combined_path, index=False)
        print(f"Combined dataset: {len(combined)} rows")
        data_path = combined_path
    except Exception as e:
        print(f"Could not combine data: {e} - using reference only")
        data_path = config.REFERENCE_DATA_PATH

    metrics = train(data_path=data_path, run_tag=trigger)

    # Promote current to reference
    if os.path.exists(config.CURRENT_DATA_PATH):
        shutil.copy(config.CURRENT_DATA_PATH, config.REFERENCE_DATA_PATH)
        print("Current data promoted to reference")

    record = {
        "event":     "retrain",
        "trigger":   trigger,
        "metrics":   metrics,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    append_record(record)
    alert_retrain(metrics, trigger=trigger)
    return metrics


def retrain_if_needed(drift_report):
    if drift_report.get("overall_drifted"):
        return retrain(trigger=f"auto-drift-{drift_report.get('drift_score', 0):.0%}")
    return None
