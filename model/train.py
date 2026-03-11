import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
)

import config

mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)


def train(data_path=None, run_tag="initial"):
    if data_path is None:
        data_path = config.REFERENCE_DATA_PATH

    df = pd.read_csv(data_path)
    X  = df[config.FEATURE_COLUMNS]
    y  = df[config.TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    params = dict(
        n_estimators=150, max_depth=8,
        min_samples_split=4, random_state=42,
        class_weight="balanced"
    )

    try:
        mlflow.set_experiment(config.EXPERIMENT_NAME)
        with mlflow.start_run(run_name=f"churn-{run_tag}") as run:
            mlflow.log_params(params)
            mlflow.set_tag("trigger", run_tag)

            model = RandomForestClassifier(**params)
            model.fit(X_train, y_train)

            y_pred  = model.predict(X_test)
            y_proba = model.predict_proba(X_test)[:, 1]

            metrics = {
                "accuracy":  round(float(accuracy_score(y_test, y_pred)),          4),
                "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
                "recall":    round(float(recall_score(y_test, y_pred,    zero_division=0)), 4),
                "f1":        round(float(f1_score(y_test, y_pred,        zero_division=0)), 4),
                "roc_auc":   round(float(roc_auc_score(y_test, y_proba)),           4),
            }
            mlflow.log_metrics(metrics)
            mlflow.sklearn.log_model(model, "model",
                                     registered_model_name=config.MODEL_NAME)
    except Exception as e:
        print(f"MLflow logging failed (continuing anyway): {e}")
        model = RandomForestClassifier(**params)
        model.fit(X_train, y_train)
        y_pred  = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        metrics = {
            "accuracy":  round(float(accuracy_score(y_test, y_pred)),          4),
            "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
            "recall":    round(float(recall_score(y_test, y_pred,    zero_division=0)), 4),
            "f1":        round(float(f1_score(y_test, y_pred,        zero_division=0)), 4),
            "roc_auc":   round(float(roc_auc_score(y_test, y_proba)),           4),
        }

    os.makedirs(os.path.dirname(config.MODEL_PATH), exist_ok=True)
    joblib.dump(model, config.MODEL_PATH)

    print(f"Model trained: {metrics}")
    return {**metrics, "trigger": run_tag}


if __name__ == "__main__":
    train()
