"""
Machine learning configuration for the
Customer Retention Intelligence Platform.
"""

from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"

PROCESSED_DATA_DIR = DATA_DIR / "processed"

TRAIN_DATA_PATH = PROCESSED_DATA_DIR / "train.csv"

# Experiment report directories

REPORTS_DIR = PROJECT_ROOT / "reports"

BASELINE_REPORTS_DIR = REPORTS_DIR / "baseline"

ADVANCED_REPORTS_DIR = REPORTS_DIR / "advanced"

# Dataset configuration

TARGET_COLUMN = "Churn"

ID_COLUMN = "customerID"

TARGET_MAPPING = {
    "No":0,
    "Yes":1
}


# Reproducibility
RANDOM_STATE = 42

# Cross-validation configuration
N_SPLITS = 5

# Supported feature sets

FEATURE_SETS = (
    "baseline",
    "enhanced"
)


# Model evaluation configuration

PRIMARY_METRIC = "average_precision"

CLASSIFICATION_THRESHOLD = 0.5

# Baseline model names

BASELINE_MODEL_NAMES = (

    "dummy",

    "logistic_regression",

    "decision_tree"

)

# Advanced model names

ADVANCED_MODEL_NAMES = (

    "random_forest",
    "gradient_boosting",
    "xgboost",
    "lightgbm"
)


# Model-specific numerical scaling

MODEL_SCALING = {

    "dummy": False,

    "logistic_regression": True,

    "decision_tree": False,

    "random_forest": False,

    "gradient_boosting": False,
    
    "xgboost": False,

    "lightgbm": False

}