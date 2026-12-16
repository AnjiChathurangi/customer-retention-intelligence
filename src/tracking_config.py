"""Configuration for MLflow experiment tracking."""

import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MLFLOW_STORAGE_DIR = PROJECT_ROOT / "mlflow_storage"

DEFAULT_TRACKING_URI = "http://127.0.0.1:5000"

REGISTERED_MODEL_NAME = "customer_churn_model"

CHAMPION_ALIAS = "champion"
CANDIDATE_ALIAS = "candidate"

EXPERIMENT_NAMES = {
    "baseline": "customer-churn-baseline",
    "advanced": "customer-churn-advanced",
    "optimization": "customer-churn-optimization",
    "calibration": "customer-churn-calibration",
    "decision_policy": "customer-churn-decision-policy",
    "production": "customer-churn-production",
}


def get_tracking_uri() -> str:
    """Return the configured MLflow tracking URI."""

    return os.getenv(
        "MLFLOW_TRACKING_URI",
        DEFAULT_TRACKING_URI,
    )


def get_experiment_name(experiment_key: str) -> str:
    """Return the configured experiment name."""

    if experiment_key not in EXPERIMENT_NAMES:
        raise ValueError(
            f"Unknown experiment key: {experiment_key}. "
            f"Available keys: {list(EXPERIMENT_NAMES)}"
        )

    return EXPERIMENT_NAMES[experiment_key]