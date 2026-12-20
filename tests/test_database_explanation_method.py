import numpy as np
import pandas as pd
import pytest

from src.prediction import ChurnPredictor

from src.explanation_service import ChurnExplainer

from src.preprocessing import RAW_FEATURES

from src.model_config import TEST_DATA_PATH


@pytest.fixture(scope="module")
def predictor():

    return ChurnPredictor()


@pytest.fixture(scope="module")
def explainer(predictor):

    return ChurnExplainer(

        predictor=predictor,

        explanation_method="tree_path_dependent",
    )


@pytest.fixture(scope="module")
def customer_data():

    data = pd.read_csv(TEST_DATA_PATH)

    return data.loc[:, list(RAW_FEATURES)]


def test_explanation_provenance(explainer):

    assert (

        explainer.explanation_method
        == "tree_path_dependent"
    )

    assert explainer.explanation_version == "1.1.0"


def test_invalid_explanation_method(predictor):

    with pytest.raises(ValueError):

        ChurnExplainer(

            predictor=predictor,

            explanation_method="unsupported",
        )


def test_full_partition_explanation_parity(

    predictor,

    explainer,

    customer_data,
):

    predictions = predictor.predict_batch(
        customer_data
    )

    explanations = explainer.explain_batch(
        customer_data
    )

    assert len(explanations) == len(customer_data)

    probabilities = np.array([

        result["churn_probability"]

        for result in explanations
    ])

    np.testing.assert_allclose(

        probabilities,

        predictions["churn_probability"].to_numpy(),

        atol=1e-12,

        rtol=0,
    )

    for result in explanations:

        assert result["explanation_method"] == (
            "tree_path_dependent"
        )

        assert result["explanation_version"] == "1.1.0"

        assert abs(
            result["reconstruction_error"]
        ) < 1e-7

        assert len(
            result["all_feature_contributions"]
        ) == 26