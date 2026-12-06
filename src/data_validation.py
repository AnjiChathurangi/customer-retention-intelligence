"""Data validation utilities for customer churn data."""

import numpy as np
import pandas as pd


EXPECTED_COLUMNS = [
    "customerID",
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
    "Churn"
]

IDENTIFIER_COLUMN = "customerID"

TARGET_COLUMN = "Churn"

NUMERICAL_FEATURES = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]

INTERNET_SERVICE_FEATURES = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies"
]

CUSTOMER_ID_PATTERN = r"[0-9]{4}-[A-Z]{5}"

EXPECTED_CATEGORIES = {
    "gender": ["Male", "Female"],
    "SeniorCitizen": [0, 1],
    "Partner": ["Yes", "No"],
    "Dependents": ["Yes", "No"],
    "PhoneService": ["Yes", "No"],
    "MultipleLines": [
        "Yes", "No", "No phone service"
    ],
    "InternetService": [
        "DSL", "Fiber optic", "No"
    ],
    "OnlineSecurity": [
        "Yes", "No", "No internet service"
    ],
    "OnlineBackup": [
        "Yes", "No", "No internet service"
    ],
    "DeviceProtection": [
        "Yes", "No", "No internet service"
    ],
    "TechSupport": [
        "Yes", "No", "No internet service"
    ],
    "StreamingTV": [
        "Yes", "No", "No internet service"
    ],
    "StreamingMovies": [
        "Yes", "No", "No internet service"
    ],
    "Contract": [
        "Month-to-month", "One year", "Two year"
    ],
    "PaperlessBilling": ["Yes", "No"],
    "PaymentMethod": [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)"
    ],
    "Churn": ["Yes", "No"]
}


def validate_schema(df: pd.DataFrame) -> dict:
    """Validate required columns and dataset structure."""

    actual_columns = df.columns.tolist()

    missing_columns = sorted(
        set(EXPECTED_COLUMNS) - set(actual_columns)
    )

    unexpected_columns = sorted(
        set(actual_columns) - set(EXPECTED_COLUMNS)
    )

    duplicate_columns = (
        df.columns[df.columns.duplicated()].tolist()
    )

    return {
        "missing_columns": missing_columns,
        "unexpected_columns": unexpected_columns,
        "duplicate_columns": duplicate_columns,
        "empty_dataset": df.empty
    }


def validate_identifiers(df: pd.DataFrame) -> dict:
    """Validate customer identifiers and duplicate records."""

    customer_ids = df[IDENTIFIER_COLUMN].astype("string")

    valid_format = customer_ids.str.fullmatch(
        CUSTOMER_ID_PATTERN,
        na=False
    )

    return {
        "duplicate_records": int(
            df.duplicated().sum()
        ),
        "duplicate_customer_ids": int(
            customer_ids.duplicated().sum()
        ),
        "missing_customer_ids": int(
            customer_ids.isna().sum()
        ),
        "blank_customer_ids": int(
            (customer_ids.str.strip() == "").sum()
        ),
        "invalid_customer_id_formats": int(
            (~valid_format).sum()
        )
    }


def validate_categories(df: pd.DataFrame) -> dict:
    """Validate categorical values against allowed domains."""

    invalid_counts = {}
    missing_counts = {}

    for column, allowed_values in EXPECTED_CATEGORIES.items():

        invalid_mask = (
            df[column].notna()
            & ~df[column].isin(allowed_values)
        )

        invalid_counts[column] = int(
            invalid_mask.sum()
        )

        missing_counts[column] = int(
            df[column].isna().sum()
        )

    return {
        "invalid_category_counts": invalid_counts,
        "missing_category_counts": missing_counts
    }


def validate_numerical_values(df: pd.DataFrame) -> dict:
    """Validate numerical values and missing charge patterns."""

    tenure = pd.to_numeric(
        df["tenure"],
        errors="coerce"
    )

    monthly_charges = pd.to_numeric(
        df["MonthlyCharges"],
        errors="coerce"
    )

    total_charges = pd.to_numeric(
        df["TotalCharges"],
        errors="coerce"
    )

    raw_total_charges = df["TotalCharges"].astype("string")

    blank_total_charges = (
        raw_total_charges.str.strip() == ""
    ).fillna(False)

    invalid_total_charges = (
        df["TotalCharges"].notna()
        & ~blank_total_charges
        & total_charges.isna()
    )

    return {
        "invalid_or_missing_tenure": int(
            tenure.isna().sum()
        ),
        "invalid_or_missing_monthly_charges": int(
            monthly_charges.isna().sum()
        ),
        "invalid_total_charges": int(
            invalid_total_charges.sum()
        ),
        "non_finite_tenure": int(
            (tenure.notna() & ~np.isfinite(tenure)).sum()
        ),
        "non_finite_monthly_charges": int(
            (
                monthly_charges.notna()
                & ~np.isfinite(monthly_charges)
            ).sum()
        ),
        "non_finite_total_charges": int(
            (
                total_charges.notna()
                & ~np.isfinite(total_charges)
            ).sum()
        ),
        "negative_tenure": int(
            (tenure < 0).sum()
        ),
        "non_integer_tenure": int(
            (
                np.isfinite(tenure)
                & (tenure % 1 != 0)
            ).sum()
        ),
        "negative_monthly_charges": int(
            (monthly_charges < 0).sum()
        ),
        "negative_total_charges": int(
            (total_charges < 0).sum()
        ),
        "missing_total_charges": int(
            total_charges.isna().sum()
        ),
        "missing_charges_positive_tenure": int(
            (
                total_charges.isna()
                & (tenure > 0)
            ).sum()
        ),
        "zero_tenure_with_recorded_charges": int(
            (
                (tenure == 0)
                & total_charges.notna()
            ).sum()
        ),
        "zero_monthly_charges": int(
            (monthly_charges == 0).sum()
        )
    }


def validate_service_consistency(df: pd.DataFrame) -> dict:
    """Validate relationships between customer services."""

    phone_inconsistency = (
        (
            (df["PhoneService"] == "No")
            & (df["MultipleLines"] != "No phone service")
        )
        |
        (
            (df["PhoneService"] == "Yes")
            & (df["MultipleLines"] == "No phone service")
        )
    )

    internet_inconsistencies = {}

    for column in INTERNET_SERVICE_FEATURES:

        inconsistent_mask = (
            (
                (df["InternetService"] == "No")
                & (df[column] != "No internet service")
            )
            |
            (
                df["InternetService"].isin(
                    ["DSL", "Fiber optic"]
                )
                & (df[column] == "No internet service")
            )
        )

        internet_inconsistencies[column] = int(
            inconsistent_mask.sum()
        )

    no_active_services = (
        (df["PhoneService"] == "No")
        & (df["InternetService"] == "No")
    )

    return {
        "phone_service_inconsistencies": int(
            phone_inconsistency.sum()
        ),
        "internet_service_inconsistencies": (
            internet_inconsistencies
        ),
        "customers_without_active_services": int(
            no_active_services.sum()
        )
    }

def validate_dataset(df: pd.DataFrame) -> dict:
    """Run all dataset validation checks."""

    report = {
        "dataset_shape": {
            "rows": int(df.shape[0]),
            "columns": int(df.shape[1])
        },
        "errors": {},
        "warnings": {},
        "checks": {},
        "is_valid": False
    }

    # Step 1: Schema validation
    schema = validate_schema(df)

    report["checks"]["schema"] = schema

    schema_errors = {
        key: value
        for key, value in schema.items()
        if value
    }

    if schema_errors:
        report["errors"]["schema"] = schema_errors
        return report

    # Step 2: Run remaining validation functions
    identifiers = validate_identifiers(df)
    categories = validate_categories(df)
    numerical = validate_numerical_values(df)
    services = validate_service_consistency(df)

    report["checks"].update({
        "identifiers": identifiers,
        "categories": categories,
        "numerical": numerical,
        "services": services
    })

    # Step 3: Identify identifier errors
    for key, count in identifiers.items():

        if count > 0:
            report["errors"][key] = count

    # Step 4: Identify categorical errors
    for column, count in (
        categories["invalid_category_counts"].items()
    ):

        if count > 0:
            report["errors"][
                f"invalid_category_{column}"
            ] = count

    for column, count in (
        categories["missing_category_counts"].items()
    ):

        if count > 0:
            report["errors"][
                f"missing_category_{column}"
            ] = count

    # Step 5: Classify numerical findings
    numerical_warning_keys = {
        "missing_total_charges",
        "zero_tenure_with_recorded_charges",
        "zero_monthly_charges"
    }

    for key, count in numerical.items():

        if count > 0:

            if key in numerical_warning_keys:
                report["warnings"][key] = count

            else:
                report["errors"][key] = count

    # Step 6: Identify service inconsistencies
    if services["phone_service_inconsistencies"] > 0:

        report["errors"]["phone_service_inconsistencies"] = (
            services["phone_service_inconsistencies"]
        )

    for column, count in (
        services["internet_service_inconsistencies"].items()
    ):

        if count > 0:
            report["errors"][
                f"internet_inconsistency_{column}"
            ] = count

    if services["customers_without_active_services"] > 0:

        report["warnings"]["customers_without_active_services"] = (
            services["customers_without_active_services"]
        )

    # Step 7: Determine final validation status
    report["is_valid"] = not bool(report["errors"])

    return report