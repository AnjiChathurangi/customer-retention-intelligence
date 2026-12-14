import json

import pandas as pd

from src.model_config import (
    FINAL_MODEL_NAME,
    FINAL_FEATURE_SET,
    FINAL_CALIBRATION_METHOD,
    FINAL_CLASSIFICATION_THRESHOLD,
    FINAL_MODEL_VERSION,
    BEST_CONFIGURATIONS_PATH,
    TEST_DATA_PATH,
    CALIBRATION_N_SPLITS,
    RANDOM_STATE,
    CHURN_LOSS,
    RETENTION_CONTACT_COST,
    RETENTION_SUCCESS_RATE,
    RETENTION_CAPACITY
)

from src.model_training import (
    prepare_training_data
)

from src.model_optimization import (
    build_optimized_model_pipeline
)

from src.model_calibration import (
    build_calibrated_model
)

def load_final_model_configuration():
    """
    Load the selected production model's optimized
    hyperparameters and decision configuration.
    """

    if not BEST_CONFIGURATIONS_PATH.is_file():

        raise FileNotFoundError(
            f"Configuration file not found: "
            f"{BEST_CONFIGURATIONS_PATH}"
        )

    with BEST_CONFIGURATIONS_PATH.open(
        "r",
        encoding="utf-8"
    ) as file:

        configurations = json.load(file)

    if FINAL_MODEL_NAME not in configurations:

        raise ValueError(
            "Selected model configuration is missing."
        )

    selected = configurations[FINAL_MODEL_NAME]

    if selected["feature_set"] != FINAL_FEATURE_SET:

        raise ValueError(
            "Selected feature set does not match "
            "the frozen production configuration."
        )

    parameters = selected["parameters"].copy()

    parameters.pop("feature_set", None)

    return {
        "model_name": FINAL_MODEL_NAME,

        "model_version": FINAL_MODEL_VERSION,

        "feature_set": FINAL_FEATURE_SET,

        "parameters": parameters,

        "calibration_method":
            FINAL_CALIBRATION_METHOD,

        "calibration_n_splits":
            CALIBRATION_N_SPLITS,

        "classification_threshold":
            FINAL_CLASSIFICATION_THRESHOLD,

        "optimization_average_precision":
            selected["best_average_precision"],

        "study_name":
            selected["study_name"],

        "random_state": RANDOM_STATE,

        "business_assumptions": {
            "churn_loss": CHURN_LOSS,

            "contact_cost":
                RETENTION_CONTACT_COST,

            "success_rate":
                RETENTION_SUCCESS_RATE,

            "capacity":
                RETENTION_CAPACITY
        }
    }

def build_final_model(configuration):
    """
    Reconstruct the optimized classification pipeline
    and apply the selected calibration method.
    """

    pipeline = build_optimized_model_pipeline(
        model_name=configuration["model_name"],

        feature_set=configuration["feature_set"],

        parameters=configuration["parameters"]
    )

    model = build_calibrated_model(
        model_pipeline=pipeline,

        method=configuration["calibration_method"]
    )

    return model

def train_final_model(X_train, y_train, configuration):
    """
    Fit the final calibrated model using
    the complete training partition.
    """

    model = build_final_model(configuration)

    model.fit(X_train, y_train)

    return model

def load_test_data():
    """
    Load the reserved held-out test dataset.
    """

    if not TEST_DATA_PATH.is_file():

        raise FileNotFoundError(
            f"Test dataset not found: "
            f"{TEST_DATA_PATH}"
        )

    return pd.read_csv(TEST_DATA_PATH)

def prepare_test_data(test_df):
    """
    Apply the existing feature and target
    extraction logic to the test partition.
    """

    return prepare_training_data(test_df)

