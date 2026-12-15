import numpy as np
import pandas as pd
import pytest
import shap

from src.model_explainability import (

    validate_probability_shap,

    aggregate_shap_contributions,

    build_feature_group_mapping
)


@pytest.fixture
def probability_explanation():

    return shap.Explanation(

        values=np.array([

            [0.10, 0.05, -0.02],

            [-0.10, 0.02, -0.03]
        ]),

        base_values=np.array([
            0.30,
            0.30
        ]),

        feature_names=[
            "feature_a",
            "feature_b",
            "feature_c"
        ]
    )


def test_probability_shap_reconstruction(
    probability_explanation
):

    probabilities = np.array([
        0.43,
        0.19
    ])

    result = validate_probability_shap(

        probability_explanation,

        probabilities
    )

    assert result["passed"].all()

    assert result["absolute_error"].max() < 1e-12


def test_invalid_probability_reconstruction(
    probability_explanation
):

    with pytest.raises(ValueError):

        validate_probability_shap(

            probability_explanation,

            np.array([0.90, 0.90])
        )


def test_probability_dimension_mismatch(
    probability_explanation
):

    with pytest.raises(ValueError):

        validate_probability_shap(

            probability_explanation,

            np.array([0.43])
        )


@pytest.mark.parametrize(

    "probabilities",

    [

        np.array([-0.1, 0.19]),

        np.array([1.1, 0.19]),

        np.array([np.nan, 0.19]),

        np.array([np.inf, 0.19])

    ]
)
def test_invalid_probability_values(
    probability_explanation,
    probabilities
):

    with pytest.raises(ValueError):

        validate_probability_shap(

            probability_explanation,

            probabilities
        )


def test_feature_grouping_additivity():

    values = pd.DataFrame({

        "tenure": [0.5, -0.3],

        "Contract_Month-to-month": [
            0.4, -0.2
        ],

        "Contract_Two year": [
            0.1, -0.4
        ]
    })

    mapping = build_feature_group_mapping(

        transformed_feature_names=(
            values.columns.tolist()
        ),

        original_feature_names=[
            "tenure",
            "Contract"
        ]
    )

    grouped = aggregate_shap_contributions(

        values,

        mapping
    )

    np.testing.assert_allclose(

        grouped.sum(axis=1),

        values.sum(axis=1),

        rtol=0,

        atol=1e-12
    )


def test_feature_grouping_values():

    values = pd.DataFrame({

        "tenure": [0.5, -0.3],

        "Contract_Month-to-month": [
            0.4, -0.2
        ],

        "Contract_Two year": [
            0.1, -0.4
        ]
    })

    mapping = build_feature_group_mapping(

        transformed_feature_names=(
            values.columns.tolist()
        ),

        original_feature_names=[
            "tenure",
            "Contract"
        ]
    )

    grouped = aggregate_shap_contributions(

        values,

        mapping
    )

    assert grouped.shape == (2, 2)

    np.testing.assert_allclose(

        grouped["Contract"].to_numpy(),

        np.array([0.5, -0.6]),

        rtol=0,

        atol=1e-12
    )


