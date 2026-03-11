import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
from datetime import datetime, timezone
from apscheduler.schedulers.background import BackgroundScheduler

import config
from monitoring.drift_detector import DriftDetector
from monitoring.metrics_tracker import append_record
from pipeline.retrainer import retrain_if_needed
from alerts.notifier import alert_drift

_scheduler = BackgroundScheduler()
_detector  = DriftDetector()


def run_drift_check():
    print(f"Running drift check at {datetime.now(timezone.utc).isoformat()}")

    if not os.path.exists(config.REFERENCE_DATA_PATH):
        print("No reference data found")
        return {"error": "No reference data"}

    if not os.path.exists(config.CURRENT_DATA_PATH):
        print("No current data found")
        return {"error": "No current data"}

    try:
        ref = pd.read_csv(config.REFERENCE_DATA_PATH)
        cur = pd.read_csv(config.CURRENT_DATA_PATH)
        cur = cur.tail(config.DRIFT_WINDOW_SIZE)

        report = _detector.detect(ref, cur)
        report_dict = report.to_dict()

        append_record({
            "event":     "drift_check",
            "report":    report_dict,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })

        if report.overall_drifted:
            print(f"Drift detected! score={report.drift_score:.0%} features={report.drifted_features}")
            alert_drift(report_dict)
            retrain_if_needed(report_dict)
        else:
            print(f"No significant drift. Score={report.drift_score:.0%}")

        return report_dict

    except Exception as e:
        print(f"Drift check error: {e}")
        import traceback
        traceback.print_exc()
        return {"error": str(e)}


def start():
    if not _scheduler.running:
        _scheduler.add_job(
            run_drift_check,
            "interval",
            seconds=config.MONITOR_INTERVAL_SEC,
            id="drift_check",
            replace_existing=True,
        )
        _scheduler.start()
        print(f"Scheduler started - checking every {config.MONITOR_INTERVAL_SEC}s")


def stop():
    if _scheduler.running:
        _scheduler.shutdown()
        print("Scheduler stopped")
