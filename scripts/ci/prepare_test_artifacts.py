"""Generate synthetic test artifacts exclusively for GitHub Actions."""

import hashlib
import json
import os

import numpy as np
import pandas as pd
import shap

from src.data_validation import (
    EXPECTED_COLUMNS,
    EXPECTED_CATEGORIES,
    INTERNET_SERVICE_FEATURES,
    validate_dataset,
)

from src.data_split import (
    split_dataset,
    validate_split,
)

from src.model_config import (
    TRAIN_DATA_PATH,
    TEST_DATA_PATH,
    EXPLANATION_BACKGROUND_PATH,
    RANDOM_STATE,
    SHAP_BACKGROUND_SIZE,
)

from src.model_training import prepare_training_data

from src.prediction import ChurnPredictor

from src.model_explainability import (
    extract_fitted_model_components,
    transform_explanation_data,
)


def generate_synthetic_dataset(
    records=7043,
    random_state=RANDOM_STATE,
):
    """Create reproducible fictional customer records."""

    rng = np.random.default_rng(random_state)

    customers = []

    for position in range(records):

        phone_service = rng.choice(["Yes", "No"])

        internet_service = rng.choice(
            ["DSL", "Fiber optic", "No"]
        )

        # Ensure at least one active service.
        if phone_service == "No" and internet_service == "No":
            internet_service = "DSL"

        tenure = int(rng.integers(0, 73))

        monthly_charges = int(rng.integers(20, 121))

        average_monthly_spend = max(
            10,
            monthly_charges + int(rng.integers(-8, 9)),
        )

        total_charges = (
            str(tenure * average_monthly_spend)
            if tenure > 0
            else " "
        )

        contract = rng.choice(
            EXPECTED_CATEGORIES["Contract"]
        )

        churn_probability = (
            0.10
            + 0.25 * (contract == "Month-to-month")
            + 0.20 * (tenure <= 12)
            + 0.10 * (internet_service == "Fiber optic")
        )

        customer = {
            "customerID": f"{position:04d}-CITST",

            "gender": rng.choice(["Female", "Male"]),

            "SeniorCitizen": int(rng.integers(0, 2)),

            "Partner": rng.choice(["Yes", "No"]),

            "Dependents": rng.choice(["Yes", "No"]),

            "tenure": tenure,

            "PhoneService": phone_service,

            "MultipleLines": (
                rng.choice(["Yes", "No"])
                if phone_service == "Yes"
                else "No phone service"
            ),

            "InternetService": internet_service,

            "Contract": contract,

            "PaperlessBilling": rng.choice(["Yes", "No"]),

            "PaymentMethod": rng.choice(
                EXPECTED_CATEGORIES["PaymentMethod"]
            ),

            "MonthlyCharges": monthly_charges,

            "TotalCharges": total_charges,

            "Churn": (
                "Yes"
                if rng.random() < churn_probability
                else "No"
            ),
        }

        for feature in INTERNET_SERVICE_FEATURES:

            customer[feature] = (
                rng.choice(["Yes", "No"])
                if internet_service != "No"
                else "No internet service"
            )

        customers.append(customer)

    return pd.DataFrame(
        customers,
        columns=EXPECTED_COLUMNS,
    )


def generate_background(train_df):
    """Generate synthetic SHAP background for the frozen model."""

    predictor = ChurnPredictor()

    preprocessor, _ = extract_fitted_model_components(
        predictor.model
    )

    background_sample = train_df.sample(
        n=SHAP_BACKGROUND_SIZE,
        random_state=RANDOM_STATE,
    )

    X_background, _ = prepare_training_data(
        background_sample
    )

    background = transform_explanation_data(
        preprocessor,
        X_background,
    )

    if background.shape != (100, 56):
        raise RuntimeError(
            f"Unexpected background shape: {background.shape}"
        )

    EXPLANATION_BACKGROUND_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    background.to_csv(
        EXPLANATION_BACKGROUND_PATH,
        index=False,
    )

    background_hash = hashlib.sha256(
        EXPLANATION_BACKGROUND_PATH.read_bytes()
    ).hexdigest()

    metadata = {
        "model_version": predictor.model_version,

        "model_sha256": predictor.metadata[
            "model_sha256"
        ],

        "background_sha256": background_hash,

        "background_records": len(background),

        "transformed_feature_names": (
            background.columns.tolist()
        ),

        "shap_version": shap.__version__,

        "source": "synthetic_ci_training_partition",

        "random_state": RANDOM_STATE,
    }

    metadata_path = (
        EXPLANATION_BACKGROUND_PATH.with_suffix(".json")
    )

    metadata_path.write_text(
        json.dumps(metadata, indent=4),
        encoding="utf-8",
    )

    return background


def main():

    # Prevent accidental execution on the local workstation.
    if os.environ.get("GITHUB_ACTIONS") != "true":

        raise RuntimeError(
            "This script must run inside GitHub Actions."
        )

    protected_paths = [
        TRAIN_DATA_PATH,
        TEST_DATA_PATH,
        EXPLANATION_BACKGROUND_PATH,
    ]

    # Never overwrite an existing dataset or background CSV.
    for path in protected_paths:

        if path.exists():

            raise FileExistsError(
                f"Refusing to overwrite existing artifact: {path}"
            )

    dataset = generate_synthetic_dataset()

    validation = validate_dataset(dataset)

    if not validation["is_valid"]:

        raise RuntimeError(
            f"Synthetic dataset invalid: {validation['errors']}"
        )

    train_df, test_df = split_dataset(dataset)

    split_validation = validate_split(
        dataset,
        train_df,
        test_df,
    )

    if (
        not split_validation["all_rows_preserved"]
        or not split_validation["all_customers_preserved"]
        or not split_validation["training_ids_unique"]
        or not split_validation["testing_ids_unique"]
        or split_validation["overlapping_customers"] != 0
    ):

        raise RuntimeError(
            "Synthetic partition validation failed."
        )

    if train_df.shape != (5634, 21):
        raise RuntimeError("Unexpected training dimensions.")

    if test_df.shape != (1409, 21):
        raise RuntimeError("Unexpected testing dimensions.")

    TRAIN_DATA_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    TRAIN_DATA_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    train_df.to_csv(TRAIN_DATA_PATH, index=False)

    test_df.to_csv(TEST_DATA_PATH, index=False)

    background = generate_background(train_df)

    print("\nSYNTHETIC CI ARTIFACTS")

    print(f"Full dataset: {dataset.shape}")

    print(f"Training dataset: {train_df.shape}")

    print(f"Testing dataset: {test_df.shape}")

    print(f"SHAP background: {background.shape}")

    print("\nTraining target distribution:")

    print(train_df["Churn"].value_counts())

    print("\nAll CI artifacts prepared successfully.")


if __name__ == "__main__":
    main()