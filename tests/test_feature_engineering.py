"""Unit tests for CustomerFeatureEngineer."""

import numpy as np
import pandas as pd
import pytest

from sklearn.exceptions import NotFittedError

from src.preprocessing import (
    CustomerDataCleaner,
    RAW_FEATURES
)

from src.feature_engineering import (
    CustomerFeatureEngineer,
    ENGINEERED_FEATURES
)

@pytest.fixture
def cleaned_customers(sample_customers):

    return CustomerDataCleaner().fit_transform(
        sample_customers
    )

def test_engineered_shape(
    cleaned_customers
):

    result = (
        CustomerFeatureEngineer()
        .fit_transform(cleaned_customers)
    )

    assert result.shape == (3, 26)


def test_engineered_features_exist(
    cleaned_customers
):

    result = (
        CustomerFeatureEngineer()
        .fit_transform(cleaned_customers)
    )

    assert result.columns.tolist() == (
        RAW_FEATURES + ENGINEERED_FEATURES
    )


def test_total_services(
    cleaned_customers
):

    result = (
        CustomerFeatureEngineer()
        .fit_transform(cleaned_customers)
    )

    assert result.loc[0, "TotalServices"] == 5


def test_automatic_payment(
    cleaned_customers
):

    result = (
        CustomerFeatureEngineer()
        .fit_transform(cleaned_customers)
    )

    assert result.loc[0, "IsAutomaticPayment"] == 0

    assert result.loc[1, "IsAutomaticPayment"] == 1


def test_service_indicators(
    cleaned_customers
):

    result = (
        CustomerFeatureEngineer()
        .fit_transform(cleaned_customers)
    )

    assert result.loc[0, "HasInternetService"] == 1

    assert result.loc[0, "HasTechSupport"] == 1


@pytest.mark.parametrize(
    "tenure,expected_group",
    [
        (0, "0-6 months"),
        (6, "0-6 months"),
        (7, "7-12 months"),
        (12, "7-12 months"),
        (13, "13-24 months"),
        (24, "13-24 months"),
        (25, "25-48 months"),
        (48, "25-48 months"),
        (49, "49+ months"),
        (72, "49+ months")
    ]
)
def test_tenure_group_boundaries(
    cleaned_customers,
    tenure,
    expected_group
):

    customer = cleaned_customers.iloc[[0]].copy()

    customer["tenure"] = tenure

    result = (
        CustomerFeatureEngineer()
        .fit_transform(customer)
    )

    assert (
        result["TenureGroup"].iloc[0]
        == expected_group
    )


def test_average_monthly_spend(
    cleaned_customers
):

    result = (
        CustomerFeatureEngineer()
        .fit_transform(cleaned_customers)
    )

    assert result.loc[
        0, "AverageMonthlySpend"
    ] == pytest.approx(70.0)

    assert result.loc[
        2, "AverageMonthlySpend"
    ] == pytest.approx(87.5)


def test_zero_tenure_average_spend(
    cleaned_customers
):

    result = (
        CustomerFeatureEngineer()
        .fit_transform(cleaned_customers)
    )

    assert result.loc[
        1, "AverageMonthlySpend"
    ] == pytest.approx(50.0)


def test_charge_difference(
    cleaned_customers
):

    result = (
        CustomerFeatureEngineer()
        .fit_transform(cleaned_customers)
    )

    assert result.loc[
        0, "ChargeDifference"
    ] == pytest.approx(0.0)

    assert result.loc[
        2, "ChargeDifference"
    ] == pytest.approx(-120.0)


def test_engineered_values_are_finite(
    cleaned_customers
):

    result = (
        CustomerFeatureEngineer()
        .fit_transform(cleaned_customers)
    )

    numerical_data = result.select_dtypes(
        include=np.number
    )

    assert np.isfinite(
        numerical_data.to_numpy()
    ).all()

    assert not result.isna().any().any()


def test_feature_engineer_does_not_modify_input(
    cleaned_customers
):

    original = cleaned_customers.copy(deep=True)

    CustomerFeatureEngineer().fit_transform(
        cleaned_customers
    )

    pd.testing.assert_frame_equal(
        cleaned_customers,
        original
    )


def test_unfitted_feature_engineer_rejected(
    cleaned_customers
):

    with pytest.raises(NotFittedError):

        CustomerFeatureEngineer().transform(
            cleaned_customers
        )


def test_feature_engineer_missing_column(
    cleaned_customers
):

    invalid_data = cleaned_customers.drop(
        columns=["InternetService"]
    )

    with pytest.raises(
        ValueError,
        match="Missing features"
    ):

        CustomerFeatureEngineer().fit_transform(
            invalid_data
        )


def test_feature_engineer_output_names(
    cleaned_customers
):

    engineer = CustomerFeatureEngineer().fit(
        cleaned_customers
    )

    assert (
        engineer.get_feature_names_out().tolist()
        == RAW_FEATURES + ENGINEERED_FEATURES
    )