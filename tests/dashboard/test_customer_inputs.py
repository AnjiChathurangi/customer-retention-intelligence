"""Tests for dashboard customer input validation."""

import json

import numpy as np
import pandas as pd
import pytest

from dashboard.components.customer_form import (
    DEFAULT_CUSTOMER,
    RAW_FEATURES,
    validate_customer_features,
)

from dashboard.views.prediction import (
    prepare_batch_records,
)


@pytest.fixture
def customer():

    return DEFAULT_CUSTOMER.copy()


@pytest.fixture
def dataframe(customer):

    return pd.DataFrame([customer])


def test_default_customer_features(customer):

    assert len(customer) == 19

    assert tuple(customer) == RAW_FEATURES

    assert validate_customer_features(customer) == []


@pytest.mark.parametrize(
    "field,value",
    [
        ("TotalCharges", None),
        ("PhoneService", "No"),
        ("MultipleLines", "No phone service"),
        ("InternetService", "No"),
        ("OnlineSecurity", "No internet service"),
        ("OnlineBackup", "No internet service"),
        ("TechSupport", "No internet service"),
    ],
)
def test_inconsistent_customer_features(
    customer,
    field,
    value,
):

    customer[field] = value

    assert validate_customer_features(customer)


def test_zero_tenure_missing_total(customer):

    customer["tenure"] = 0

    customer["TotalCharges"] = None

    assert validate_customer_features(customer) == []


def test_valid_batch_records(dataframe):

    records = prepare_batch_records(dataframe)

    assert len(records) == 1

    assert records[0] == DEFAULT_CUSTOMER


def test_batch_records_json_serializable(dataframe):

    records = prepare_batch_records(dataframe)

    json.dumps(
        records,
        allow_nan=False,
    )


def test_batch_column_order(dataframe):

    dataframe = dataframe[
        list(reversed(RAW_FEATURES))
    ]

    records = prepare_batch_records(dataframe)

    assert tuple(records[0]) == RAW_FEATURES


def test_missing_feature(dataframe):

    dataframe = dataframe.drop(
        columns=["Contract"]
    )

    with pytest.raises(
        ValueError,
        match="Missing features",
    ):

        prepare_batch_records(dataframe)


@pytest.mark.parametrize(
    "column",
    ["customerID", "Churn"],
)
def test_unexpected_columns(dataframe, column):

    dataframe[column] = "Unexpected"

    with pytest.raises(
        ValueError,
        match="Unexpected columns",
    ):

        prepare_batch_records(dataframe)


def test_duplicate_columns(dataframe):

    dataframe = pd.concat(
        [
            dataframe,
            dataframe[["Contract"]],
        ],
        axis=1,
    )

    with pytest.raises(
        ValueError,
        match="Duplicate feature",
    ):

        prepare_batch_records(dataframe)


def test_empty_dataframe():

    dataframe = pd.DataFrame(
        columns=RAW_FEATURES
    )

    with pytest.raises(
        ValueError,
        match="empty",
    ):

        prepare_batch_records(dataframe)


def test_batch_size_limit(dataframe):

    dataframe = pd.concat(
        [dataframe] * 1001,
        ignore_index=True,
    )

    with pytest.raises(
        ValueError,
        match="Maximum batch size",
    ):

        prepare_batch_records(dataframe)


@pytest.mark.parametrize(
    "field,value",
    [
        ("SeniorCitizen", 2),
        ("tenure", -1),
        ("tenure", 1.5),
        ("tenure", 2147483648),
        ("MonthlyCharges", -1.0),
        ("MonthlyCharges", np.inf),
        ("MonthlyCharges", np.nan),
        ("TotalCharges", np.nan),
        ("Contract", ""),
        ("Contract", None),
    ],
)
def test_invalid_batch_values(
    customer,
    field,
    value,
):

    customer[field] = value

    dataframe = pd.DataFrame([customer])

    with pytest.raises(ValueError):

        prepare_batch_records(dataframe)


def test_batch_zero_tenure_missing_total(customer):

    customer["tenure"] = 0

    customer["TotalCharges"] = np.nan

    records = prepare_batch_records(
        pd.DataFrame([customer])
    )

    assert records[0]["TotalCharges"] is None

    json.dumps(records, allow_nan=False)


def test_batch_does_not_modify_input(dataframe):

    original = dataframe.copy(deep=True)

    prepare_batch_records(dataframe)

    pd.testing.assert_frame_equal(
        dataframe,
        original,
    )