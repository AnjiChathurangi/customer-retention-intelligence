"""Unit tests for CustomerDataCleaner."""

import numpy as np
import pandas as pd
import pytest

from sklearn.exceptions import NotFittedError

from src.preprocessing import (
    CustomerDataCleaner,
    RAW_FEATURES
)

def test_cleaner_preserves_shape(
    sample_customers
):

    cleaner = CustomerDataCleaner()

    result = cleaner.fit_transform(
        sample_customers
    )

    assert result.shape == (3, 19)


def test_zero_tenure_imputation(
    sample_customers
):

    result = CustomerDataCleaner().fit_transform(
        sample_customers
    )

    assert result.loc[1, "TotalCharges"] == 0.0


def test_total_charges_numeric_conversion(
    sample_customers
):

    result = CustomerDataCleaner().fit_transform(
        sample_customers
    )

    assert pd.api.types.is_numeric_dtype(
        result["TotalCharges"]
    )

    assert result.loc[0, "TotalCharges"] == 840.0


def test_cleaner_does_not_modify_input(
    sample_customers
):

    original = sample_customers.copy(deep=True)

    CustomerDataCleaner().fit_transform(
        sample_customers
    )

    pd.testing.assert_frame_equal(
        sample_customers,
        original
    )


def test_missing_feature_rejected(
    sample_customers
):

    invalid_data = sample_customers.drop(
        columns=["tenure"]
    )

    with pytest.raises(
        ValueError,
        match="Missing features"
    ):

        CustomerDataCleaner().fit_transform(
            invalid_data
        )


def test_unexpected_feature_rejected(
    sample_customers
):

    invalid_data = sample_customers.copy()

    invalid_data["Churn"] = "Yes"

    with pytest.raises(
        ValueError,
        match="Unexpected features"
    ):

        CustomerDataCleaner().fit_transform(
            invalid_data
        )


def test_duplicate_columns_rejected(
    sample_customers
):

    invalid_data = pd.concat(
        [
            sample_customers,
            sample_customers[["tenure"]]
        ],
        axis=1
    )

    with pytest.raises(
        ValueError,
        match="Duplicate feature columns"
    ):

        CustomerDataCleaner().fit_transform(
            invalid_data
        )


def test_non_dataframe_rejected(
    sample_customers
):

    with pytest.raises(
        TypeError,
        match="pandas DataFrame"
    ):

        CustomerDataCleaner().fit_transform(
            sample_customers.to_numpy()
        )



@pytest.mark.parametrize(
    "column,value,message",
    [
        (
            "tenure",
            -1,
            "Negative values"
        ),
        (
            "MonthlyCharges",
            -50.0,
            "Negative values"
        ),
        (
            "TotalCharges",
            "-100",
            "Negative values"
        ),
        (
            "MonthlyCharges",
            np.inf,
            "Non-finite values"
        ),
        (
            "tenure",
            2.5,
            "whole months"
        ),
        (
            "MonthlyCharges",
            np.nan,
            "Missing tenure or monthly charges"
        ),
        (
            "TotalCharges",
            " ",
            "Unexpected missing TotalCharges"
        )
    ]
)
def test_invalid_numerical_values(
    sample_customers,
    column,
    value,
    message
):

    invalid_data = sample_customers.copy()

    invalid_data[column] = (
        invalid_data[column].astype(object)
    )

    invalid_data.loc[0, column] = value

    with pytest.raises(
        ValueError,
        match=message
    ):

        CustomerDataCleaner().fit_transform(
            invalid_data
        )


@pytest.mark.parametrize(
    "value",
    [2, -1, np.nan, 0.5]
)
def test_invalid_senior_citizen(
    sample_customers,
    value
):

    invalid_data = sample_customers.copy()

    invalid_data["SeniorCitizen"] = (
        invalid_data["SeniorCitizen"].astype(object)
    )

    invalid_data.loc[0, "SeniorCitizen"] = value

    with pytest.raises(
        ValueError,
        match="SeniorCitizen"
    ):

        CustomerDataCleaner().fit_transform(
            invalid_data
        )


@pytest.mark.parametrize(
    "value",
    [None, "", "   ", 123]
)
def test_invalid_categorical_value(
    sample_customers,
    value
):

    invalid_data = sample_customers.copy()

    invalid_data["Contract"] = (
        invalid_data["Contract"].astype(object)
    )

    invalid_data.loc[0, "Contract"] = value

    with pytest.raises(ValueError):

        CustomerDataCleaner().fit_transform(
            invalid_data
        )


def test_unfitted_cleaner_rejected(
    sample_customers
):

    cleaner = CustomerDataCleaner()

    with pytest.raises(NotFittedError):

        cleaner.transform(
            sample_customers
        )



def test_cleaner_column_order(
    sample_customers
):

    reversed_columns = (
        sample_customers.columns[::-1]
    )

    reordered_data = sample_customers[
        reversed_columns
    ]

    result = CustomerDataCleaner().fit_transform(
        reordered_data
    )

    assert result.columns.tolist() == RAW_FEATURES


def test_cleaner_feature_names(
    sample_customers
):

    cleaner = CustomerDataCleaner().fit(
        sample_customers
    )

    assert (
        cleaner.get_feature_names_out().tolist()
        == RAW_FEATURES
    )


