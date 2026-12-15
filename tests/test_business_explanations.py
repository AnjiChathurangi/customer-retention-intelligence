import json

import numpy as np
import pandas as pd
import pytest

from src.business_explanations import (
    FEATURE_DISPLAY_NAMES,
    RETENTION_ACTIONS,
    format_feature_value,
    build_business_explanation
)

from src.preprocessing import RAW_FEATURES

from src.feature_engineering import (
    ENGINEERED_FEATURES
)


@pytest.fixture
def customer_features():

    return pd.Series({

        "tenure": 1,
        "Contract": "Month-to-month",
        "MonthlyCharges": 85.50,
        "TechSupport": "No",
        "SeniorCitizen": 1,
        "gender": "Female",
        "TotalServices": 3
    })


@pytest.fixture
def contributions():

    return pd.Series({

        "tenure": 1.40,
        "Contract": 0.45,
        "MonthlyCharges": -0.20,
        "TechSupport": 0.15,
        "SeniorCitizen": 0.09,
        "gender": 0.0,
        "TotalServices": -0.05
    })

@pytest.mark.parametrize(

    "feature,value,expected",

    [

        ("tenure", 1, "1 month"),
        ("tenure", 12, "12 months"),
        ("tenure", 0, "0 months"),
        ("SeniorCitizen", 1, "Yes"),
        ("SeniorCitizen", 0, "No"),
        ("IsAutomaticPayment", 1, "Yes"),
        ("HasTechSupport", 0, "No"),
        ("MonthlyCharges", 85.5, "85.50"),
        ("TotalCharges", 1500.25, "1,500.25"),
        ("Contract", "Two year", "Two year"),
        ("TotalServices", 3, "3"),
        ("MonthlyCharges", np.nan, "Not available")

    ]
)
def test_format_feature_value(
    feature,
    value,
    expected
):

    assert format_feature_value(
        feature,
        value
    ) == expected


def test_display_names_cover_all_features():

    expected_features = (

        set(RAW_FEATURES)

        | set(ENGINEERED_FEATURES)
    )

    assert set(FEATURE_DISPLAY_NAMES) == (
        expected_features
    )


def test_explanation_structure(
    customer_features,
    contributions
):

    result = build_business_explanation(
        customer_features,
        contributions
    )

    assert set(result) == {

        "risk_increasing_factors",
        "risk_decreasing_factors",
        "contribution_unit"
    }


def test_positive_contribution_order(
    customer_features,
    contributions
):

    result = build_business_explanation(
        customer_features,
        contributions
    )

    values = [

        item["contribution"]

        for item in result[
            "risk_increasing_factors"
        ]
    ]

    assert all(value > 0 for value in values)

    assert values == sorted(
        values,
        reverse=True
    )


def test_negative_contribution_order(
    customer_features,
    contributions
):

    result = build_business_explanation(
        customer_features,
        contributions
    )

    values = [

        item["contribution"]

        for item in result[
            "risk_decreasing_factors"
        ]
    ]

    assert all(value < 0 for value in values)

    assert values == sorted(values)


def test_top_n_limit(
    customer_features,
    contributions
):

    result = build_business_explanation(
        customer_features,
        contributions,
        top_n=2
    )

    assert len(
        result["risk_increasing_factors"]
    ) == 2

    assert len(
        result["risk_decreasing_factors"]
    ) == 2


def test_zero_contributions_excluded(
    customer_features,
    contributions
):

    result = build_business_explanation(
        customer_features,
        contributions
    )

    records = (

        result["risk_increasing_factors"]

        + result["risk_decreasing_factors"]
    )

    assert all(

        item["feature"] != "gender"

        for item in records
    )


def test_contribution_unit(
    customer_features,
    contributions
):

    result = build_business_explanation(
        customer_features,
        contributions
    )

    assert result["contribution_unit"] == (
        "calibrated_log_odds"
    )


def test_retention_action_available(
    customer_features,
    contributions
):

    result = build_business_explanation(
        customer_features,
        contributions
    )

    tenure_record = result[
        "risk_increasing_factors"
    ][0]

    assert tenure_record["feature"] == "tenure"

    assert tenure_record["suggested_action"] == (
        RETENTION_ACTIONS["tenure"]
    )


def test_demographic_action_excluded(
    customer_features,
    contributions
):

    result = build_business_explanation(
        customer_features,
        contributions
    )

    senior_record = next(

        item

        for item in result[
            "risk_increasing_factors"
        ]

        if item["feature"] == "SeniorCitizen"
    )

    assert senior_record["suggested_action"] is None


def test_protective_factors_have_no_actions(
    customer_features,
    contributions
):

    result = build_business_explanation(
        customer_features,
        contributions
    )

    assert all(

        item["suggested_action"] is None

        for item in result[
            "risk_decreasing_factors"
        ]
    )


def test_business_explanation_json_serialization(
    customer_features,
    contributions
):

    result = build_business_explanation(
        customer_features,
        contributions
    )

    serialized = json.dumps(
        result,
        allow_nan=False
    )

    assert json.loads(serialized) == result


@pytest.mark.parametrize(
    "top_n",
    [0, -1, 1.5, "5"]
)
def test_invalid_top_n(
    customer_features,
    contributions,
    top_n
):

    with pytest.raises(ValueError):

        build_business_explanation(
            customer_features,
            contributions,
            top_n=top_n
        )


def test_missing_feature_value(
    customer_features,
    contributions
):

    invalid_features = customer_features.drop(
        "tenure"
    )

    with pytest.raises(ValueError):

        build_business_explanation(
            invalid_features,
            contributions
        )


@pytest.mark.parametrize(
    "invalid_value",
    [np.nan, np.inf, -np.inf]
)
def test_nonfinite_contributions(
    customer_features,
    contributions,
    invalid_value
):

    invalid_contributions = contributions.copy()

    invalid_contributions["tenure"] = invalid_value

    with pytest.raises(ValueError):

        build_business_explanation(
            customer_features,
            invalid_contributions
        )


def test_duplicate_contribution_features(
    customer_features,
    contributions
):

    invalid_contributions = pd.concat([

        contributions,

        contributions.iloc[:1]
    ])

    with pytest.raises(ValueError):

        build_business_explanation(
            customer_features,
            invalid_contributions
        )


def test_invalid_customer_feature_type(
    contributions
):

    with pytest.raises(TypeError):

        build_business_explanation(
            {},
            contributions
        )


def test_invalid_contribution_type(
    customer_features
):

    with pytest.raises(TypeError):

        build_business_explanation(
            customer_features,
            []
        )


