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

OPTIMIZATION_REPORTS_DIR = REPORTS_DIR / "optimization"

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

# Hyperparameter Optimization Configuration

OPTIMIZATION_MODEL_NAMES = (
    "logistic_regression",
    "random_forest",
    "gradient_boosting",
    "xgboost",
    "lightgbm"
)


OPTIMIZATION_DIRECTION = "maximize"


OPTIMIZATION_TRIALS = {
    "logistic_regression": 30,
    "random_forest": 40,
    "gradient_boosting": 40,
    "xgboost": 50,
    "lightgbm": 50
}


OPTIMIZATION_SMOKE_TEST_TRIALS = 2

OPTIMIZATION_N_JOBS = 1

OPTIMIZATION_SAMPLER_SEED = RANDOM_STATE

OPTIMIZATION_DB_PATH = (
    OPTIMIZATION_REPORTS_DIR
    / "optuna_studies.db"
)

OPTIMIZATION_STUDY_VERSION = "v1"

# Probability calibration configuration

CALIBRATION_METHODS = (
    "uncalibrated",
    "sigmoid",
    "isotonic"
)

CALIBRATION_N_SPLITS = 3

CALIBRATION_PRIMARY_METRIC = "brier_score"

CALIBRATION_N_BINS = 10


# Threshold optimization configuration

THRESHOLD_MIN = 0.01

THRESHOLD_MAX = 0.99

THRESHOLD_STEP = 0.01


# Business decision configuration

CHURN_LOSS = 300.0

RETENTION_CONTACT_COST = 10.0

RETENTION_SUCCESS_RATE = 0.30

RETENTION_CAPACITY = 0.30

# Final production model configuration

FINAL_MODEL_NAME = "gradient_boosting"

FINAL_FEATURE_SET = "enhanced"

FINAL_CALIBRATION_METHOD = "sigmoid"

FINAL_CLASSIFICATION_THRESHOLD = 0.35

FINAL_MODEL_VERSION = "1.0.0"


# Final evaluation paths

TEST_DATA_PATH = PROCESSED_DATA_DIR / "test.csv"

FINAL_REPORTS_DIR = REPORTS_DIR / "final"

BEST_CONFIGURATIONS_PATH = (
    OPTIMIZATION_REPORTS_DIR
    / "best_model_configurations.json"
)


# Production model artifact paths

MODEL_ARTIFACT_DIR = PROJECT_ROOT / "models"

FINAL_MODEL_PATH = (
    MODEL_ARTIFACT_DIR
    / "churn_model.joblib"
)

FINAL_METADATA_PATH = (
    MODEL_ARTIFACT_DIR
    / "model_metadata.json"
)

# Explainable AI Configuration

EXPLAINABILITY_REPORTS_DIR = (
    REPORTS_DIR / "explainability"
)

EXPLAINABILITY_RANDOM_STATE = RANDOM_STATE

SHAP_BACKGROUND_SIZE = 100

SHAP_GLOBAL_SAMPLE_SIZE = 500

SHAP_LOCAL_SAMPLE_SIZE = 10

SHAP_MAX_DISPLAY = 15

# Production explanation configuration

EXPLANATION_TOP_N = 5

EXPLANATION_CONTRIBUTION_TOLERANCE = 1e-10

EXPLANATION_PROBABILITY_TOLERANCE = 1e-7

EXPLANATION_BACKGROUND_PATH = (
    MODEL_ARTIFACT_DIR
    / "explanation_background.csv"
)

