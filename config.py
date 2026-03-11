import os

# MLflow
MLFLOW_TRACKING_URI  = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
EXPERIMENT_NAME      = "churn-prediction"
MODEL_NAME           = "churn-classifier"

# Drift thresholds
PSI_THRESHOLD        = 0.2
KS_P_VALUE           = 0.05
DRIFT_WINDOW_SIZE    = 500
RETRAIN_THRESHOLD    = 0.3

# Scheduler (seconds between checks)
MONITOR_INTERVAL_SEC = 60

# Slack (optional)
SLACK_WEBHOOK_URL    = os.getenv("SLACK_WEBHOOK_URL", "")

# Paths
BASE_DIR             = os.path.dirname(os.path.abspath(__file__))
DATA_DIR             = os.path.join(BASE_DIR, "data")
REFERENCE_DATA_PATH  = os.path.join(DATA_DIR, "reference.csv")
CURRENT_DATA_PATH    = os.path.join(DATA_DIR, "current.csv")
MODEL_PATH           = os.path.join(BASE_DIR, "model", "model.joblib")
METRICS_LOG_PATH     = os.path.join(DATA_DIR, "metrics_log.json")

# Features
FEATURE_COLUMNS = [
    "tenure", "monthly_charges", "total_charges",
    "num_products", "support_calls", "satisfaction_score",
    "contract_type", "payment_method"
]
TARGET_COLUMN        = "churn"
NUMERIC_FEATURES     = ["tenure", "monthly_charges", "total_charges",
                        "num_products", "support_calls", "satisfaction_score"]
CATEGORICAL_FEATURES = ["contract_type", "payment_method"]
