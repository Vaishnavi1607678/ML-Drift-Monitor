import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import requests
from datetime import datetime, timezone

import config


def _post(payload):
    url = config.SLACK_WEBHOOK_URL
    if not url:
        print("Slack webhook not configured - skipping alert")
        return False
    try:
        r = requests.post(url, json=payload, timeout=5)
        if r.status_code == 200:
            print("Slack alert sent")
            return True
        print(f"Slack error {r.status_code}: {r.text}")
    except Exception as e:
        print(f"Slack request failed: {e}")
    return False


def alert_drift(report):
    drifted = report.get("drifted_features", [])
    score   = report.get("drift_score", 0)
    text    = (
        f"*ML Model Drift Detected*\n"
        f"Drift Score: {score:.0%} of features drifted\n"
        f"Drifted Features: {', '.join(drifted) if drifted else 'None'}\n"
        f"Time: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}"
    )
    return _post({"text": text})


def alert_retrain(metrics, trigger="auto"):
    text = (
        f"*Model Retrained Successfully*\n"
        f"Trigger: {trigger}\n"
        f"ROC-AUC: {metrics.get('roc_auc', 'n/a')}\n"
        f"F1: {metrics.get('f1', 'n/a')}\n"
        f"Time: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}"
    )
    return _post({"text": text})
