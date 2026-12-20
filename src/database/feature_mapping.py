"""Map database snapshots to production model features."""

import pandas as pd

from src.preprocessing import RAW_FEATURES

from src.database.models import CustomerSnapshot


FEATURE_COLUMN_MAPPING = {

    "gender": "gender",

    "SeniorCitizen": "senior_citizen",

    "Partner": "partner",

    "Dependents": "dependents",

    "tenure": "tenure",

    "PhoneService": "phone_service",

    "MultipleLines": "multiple_lines",

    "InternetService": "internet_service",

    "OnlineSecurity": "online_security",

    "OnlineBackup": "online_backup",

    "DeviceProtection": "device_protection",

    "TechSupport": "tech_support",

    "StreamingTV": "streaming_tv",

    "StreamingMovies": "streaming_movies",

    "Contract": "contract",

    "PaperlessBilling": "paperless_billing",

    "PaymentMethod": "payment_method",

    "MonthlyCharges": "monthly_charges",

    "TotalCharges": "total_charges",
}


def validate_feature_mapping() -> None:
    """Verify compatibility with the production input schema."""

    if set(FEATURE_COLUMN_MAPPING) != set(RAW_FEATURES):

        raise ValueError(
            "Database mapping does not match model features."
        )

    database_columns = set(
        CustomerSnapshot.__table__.columns.keys()
    )

    mapped_columns = list(
        FEATURE_COLUMN_MAPPING.values()
    )

    if len(mapped_columns) != len(set(mapped_columns)):

        raise ValueError(
            "Duplicate database feature mappings detected."
        )

    if not set(mapped_columns).issubset(database_columns):

        raise ValueError(
            "Mapped database columns do not exist."
        )


def snapshot_to_model_input(
    snapshot: CustomerSnapshot,
) -> dict:
    """Convert a database snapshot into model input."""

    validate_feature_mapping()

    if not isinstance(snapshot, CustomerSnapshot):

        raise TypeError(
            "Expected a CustomerSnapshot instance."
        )

    result = {}

    for feature in RAW_FEATURES:

        column = FEATURE_COLUMN_MAPPING[feature]

        value = getattr(snapshot, column)

        if feature in {"MonthlyCharges", "TotalCharges"}:

            value = (
                float(value)
                if value is not None
                else float("nan")
            )

        result[feature] = value

    return result


def snapshots_to_dataframe(
    snapshots: list[CustomerSnapshot],
) -> pd.DataFrame:
    """Convert multiple snapshots into model-ready data."""

    if not snapshots:

        raise ValueError(
            "At least one customer snapshot is required."
        )

    return pd.DataFrame(

        [
            snapshot_to_model_input(snapshot)
            for snapshot in snapshots
        ],

        columns=RAW_FEATURES,
    )