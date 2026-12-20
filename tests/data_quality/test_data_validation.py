"""Tests for historical customer dataset validation."""

import numpy as np
import pandas as pd
import pytest

from src.data_validation import (
    EXPECTED_COLUMNS,
    EXPECTED_CATEGORIES,
    INTERNET_SERVICE_FEATURES,
    validate_schema,
    validate_identifiers,
    validate_categories,
    validate_numerical_values,
    validate_service_consistency,
    validate_dataset,
)


# Schema validation


def test_valid_schema(valid_dataset):

    result = validate_schema(valid_dataset)

    assert result == {
        "missing_columns": [],
        "unexpected_columns": [],
        "duplicate_columns": [],
        "empty_dataset": False,
    }


def test_missing_column(valid_dataset):

    dataset = valid_dataset.drop(columns=["Contract"])

    result = validate_schema(dataset)

    assert result["missing_columns"] == ["Contract"]


def test_unexpected_column(valid_dataset):

    valid_dataset["unexpected"] = 1

    result = validate_schema(valid_dataset)

    assert result["unexpected_columns"] == [
        "unexpected"
    ]


def test_duplicate_column(valid_dataset):

    dataset = pd.concat(
        [
            valid_dataset,
            valid_dataset[["Contract"]],
        ],
        axis=1,
    )

    result = validate_schema(dataset)

    assert result["duplicate_columns"] == ["Contract"]


def test_empty_dataset():

    dataset = pd.DataFrame(
        columns=EXPECTED_COLUMNS
    )

    result = validate_dataset(dataset)

    assert result["is_valid"] is False

    assert result["errors"]["schema"][
        "empty_dataset"
    ] is True


def test_schema_failure_stops_validation(valid_dataset):

    dataset = valid_dataset.drop(
        columns=["customerID"]
    )

    result = validate_dataset(dataset)

    assert result["is_valid"] is False

    assert "schema" in result["errors"]

    assert "identifiers" not in result["checks"]


# Identifier validation


def test_valid_identifiers(valid_dataset):

    result = validate_identifiers(valid_dataset)

    assert all(
        value == 0
        for value in result.values()
    )


def test_duplicate_records(valid_dataset):

    dataset = pd.concat(
        [
            valid_dataset,
            valid_dataset.iloc[[0]],
        ],
        ignore_index=True,
    )

    result = validate_identifiers(dataset)

    assert result["duplicate_records"] == 1

    assert result["duplicate_customer_ids"] == 1


def test_duplicate_customer_identifier(valid_dataset):

    valid_dataset.loc[1, "customerID"] = (
        valid_dataset.loc[0, "customerID"]
    )

    result = validate_identifiers(valid_dataset)

    assert result["duplicate_customer_ids"] == 1


@pytest.mark.parametrize(
    "value,expected_key",
    [
        (None, "missing_customer_ids"),
        ("", "blank_customer_ids"),
        ("   ", "blank_customer_ids"),
        ("INVALID", "invalid_customer_id_formats"),
        ("123-ABCDE", "invalid_customer_id_formats"),
        ("1234-abcde", "invalid_customer_id_formats"),
    ],
)
def test_invalid_customer_identifiers(
    valid_dataset,
    value,
    expected_key,
):

    valid_dataset.loc[0, "customerID"] = value

    result = validate_dataset(valid_dataset)

    assert result["is_valid"] is False

    assert result["errors"][expected_key] == 1


# Categorical validation


def test_valid_categories(valid_dataset):

    result = validate_categories(valid_dataset)

    assert all(
        value == 0
        for value in result[
            "invalid_category_counts"
        ].values()
    )

    assert all(
        value == 0
        for value in result[
            "missing_category_counts"
        ].values()
    )


@pytest.mark.parametrize(
    "column",
    list(EXPECTED_CATEGORIES),
)
def test_invalid_category(
    valid_dataset,
    column,
):

    valid_dataset[column] = (
        valid_dataset[column].astype(object)
    )

    valid_dataset.loc[0, column] = (
        "INVALID_CATEGORY"
    )

    result = validate_dataset(valid_dataset)

    assert result["is_valid"] is False

    assert result["errors"][
        f"invalid_category_{column}"
    ] == 1


@pytest.mark.parametrize(
    "column",
    list(EXPECTED_CATEGORIES),
)
def test_missing_category(
    valid_dataset,
    column,
):

    valid_dataset[column] = (
        valid_dataset[column].astype(object)
    )

    valid_dataset.loc[0, column] = None

    result = validate_dataset(valid_dataset)

    assert result["is_valid"] is False

    assert result["errors"][
        f"missing_category_{column}"
    ] == 1


# Numerical validation


def test_valid_numerical_values(valid_dataset):

    result = validate_numerical_values(
        valid_dataset
    )

    assert all(
        value == 0
        for value in result.values()
    )


@pytest.mark.parametrize(
    "column,value,expected_error",
    [
        (
            "tenure",
            "invalid",
            "invalid_or_missing_tenure",
        ),
        (
            "tenure",
            None,
            "invalid_or_missing_tenure",
        ),
        (
            "MonthlyCharges",
            "invalid",
            "invalid_or_missing_monthly_charges",
        ),
        (
            "MonthlyCharges",
            None,
            "invalid_or_missing_monthly_charges",
        ),
        (
            "TotalCharges",
            "invalid",
            "invalid_total_charges",
        ),
        (
            "tenure",
            np.inf,
            "non_finite_tenure",
        ),
        (
            "MonthlyCharges",
            np.inf,
            "non_finite_monthly_charges",
        ),
        (
            "TotalCharges",
            np.inf,
            "non_finite_total_charges",
        ),
        (
            "tenure",
            -1,
            "negative_tenure",
        ),
        (
            "tenure",
            1.5,
            "non_integer_tenure",
        ),
        (
            "MonthlyCharges",
            -1,
            "negative_monthly_charges",
        ),
        (
            "TotalCharges",
            -1,
            "negative_total_charges",
        ),
    ],
)
def test_invalid_numerical_values(
    valid_dataset,
    column,
    value,
    expected_error,
):

    valid_dataset[column] = (
        valid_dataset[column].astype(object)
    )

    valid_dataset.loc[0, column] = value

    result = validate_dataset(valid_dataset)

    assert result["is_valid"] is False

    assert result["errors"][expected_error] == 1


@pytest.mark.parametrize(
    "missing_value",
    [None, "", "   "],
)
def test_missing_charges_positive_tenure(
    valid_dataset,
    missing_value,
):

    valid_dataset["TotalCharges"] = (
        valid_dataset["TotalCharges"].astype(object)
    )

    valid_dataset.loc[0, "TotalCharges"] = (
        missing_value
    )

    result = validate_dataset(valid_dataset)

    assert result["is_valid"] is False

    assert result["errors"][
        "missing_charges_positive_tenure"
    ] == 1


def test_zero_tenure_missing_charges(valid_dataset):

    valid_dataset["TotalCharges"] = (
        valid_dataset["TotalCharges"].astype(object)
    )

    valid_dataset.loc[0, "tenure"] = 0

    valid_dataset.loc[0, "TotalCharges"] = ""

    result = validate_dataset(valid_dataset)

    assert result["is_valid"] is True

    assert result["warnings"][
        "missing_total_charges"
    ] == 1


def test_zero_tenure_recorded_charges(valid_dataset):

    valid_dataset.loc[0, "tenure"] = 0

    result = validate_dataset(valid_dataset)

    assert result["is_valid"] is True

    assert result["warnings"][
        "zero_tenure_with_recorded_charges"
    ] == 1


def test_zero_monthly_charges(valid_dataset):

    valid_dataset.loc[0, "MonthlyCharges"] = 0

    result = validate_dataset(valid_dataset)

    assert result["is_valid"] is True

    assert result["warnings"][
        "zero_monthly_charges"
    ] == 1


# Service consistency


def test_valid_service_consistency(valid_dataset):

    result = validate_service_consistency(
        valid_dataset
    )

    assert result[
        "phone_service_inconsistencies"
    ] == 0

    assert result[
        "customers_without_active_services"
    ] == 0

    assert all(
        value == 0
        for value in result[
            "internet_service_inconsistencies"
        ].values()
    )


@pytest.mark.parametrize(
    "phone_service,multiple_lines",
    [
        ("No", "Yes"),
        ("Yes", "No phone service"),
    ],
)
def test_phone_service_inconsistency(
    valid_dataset,
    phone_service,
    multiple_lines,
):

    valid_dataset.loc[0, "PhoneService"] = (
        phone_service
    )

    valid_dataset.loc[0, "MultipleLines"] = (
        multiple_lines
    )

    result = validate_dataset(valid_dataset)

    assert result["is_valid"] is False

    assert result["errors"][
        "phone_service_inconsistencies"
    ] == 1


@pytest.mark.parametrize(
    "feature",
    INTERNET_SERVICE_FEATURES,
)
@pytest.mark.parametrize(
    "internet_service,feature_value",
    [
        ("No", "Yes"),
        ("Fiber optic", "No internet service"),
    ],
)
def test_internet_service_inconsistency(
    valid_dataset,
    feature,
    internet_service,
    feature_value,
):

    valid_dataset.loc[0, "InternetService"] = (
        internet_service
    )

    valid_dataset.loc[0, feature] = feature_value

    result = validate_dataset(valid_dataset)

    assert result["is_valid"] is False

    assert result["errors"][
        f"internet_inconsistency_{feature}"
    ] == 1


def test_customer_without_active_services(
    valid_dataset,
):

    valid_dataset.loc[0, "PhoneService"] = "No"

    valid_dataset.loc[0, "MultipleLines"] = (
        "No phone service"
    )

    valid_dataset.loc[0, "InternetService"] = "No"

    for feature in INTERNET_SERVICE_FEATURES:

        valid_dataset.loc[0, feature] = (
            "No internet service"
        )

    result = validate_dataset(valid_dataset)

    assert result["is_valid"] is True

    assert result["warnings"][
        "customers_without_active_services"
    ] == 1


# Complete validation report


def test_complete_valid_dataset(valid_dataset):

    result = validate_dataset(valid_dataset)

    assert result["is_valid"] is True

    assert result["errors"] == {}

    assert result["warnings"] == {}

    assert result["dataset_shape"] == {
        "rows": 40,
        "columns": 21,
    }

    assert set(result["checks"]) == {
        "schema",
        "identifiers",
        "categories",
        "numerical",
        "services",
    }


def test_validation_does_not_modify_input(
    valid_dataset,
):

    original = valid_dataset.copy(deep=True)

    validate_dataset(valid_dataset)

    pd.testing.assert_frame_equal(
        valid_dataset,
        original,
    )