import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from scipy.special import expit

from src.prediction import ChurnPredictor

from src.explanation_service import ChurnExplainer

from src.model_training import (
    load_training_data,
    prepare_training_data
)

from src.model_config import (
    EXPLANATION_BACKGROUND_PATH,
    EXPLANATION_PROBABILITY_TOLERANCE,
    EXPLANATION_TOP_N
)


@pytest.fixture(scope="module")
def predictor():

    return ChurnPredictor()


@pytest.fixture(scope="module")
def explainer(predictor):

    return ChurnExplainer(
        predictor=predictor
    )


@pytest.fixture(scope="module")
def customer_sample():

    train_df = load_training_data()

    sample = train_df.sample(
        n=10,
        random_state=42
    )

    X, _ = prepare_training_data(sample)

    return X


@pytest.fixture(scope="module")
def batch_explanations(
    explainer,
    customer_sample
):

    return explainer.explain_batch(
        customer_sample
    )


@pytest.fixture
def copied_background(tmp_path):

    source = EXPLANATION_BACKGROUND_PATH

    destination = (

        tmp_path / source.name
    )

    destination.write_bytes(
        source.read_bytes()
    )

    destination.with_suffix(".json").write_bytes(

        source.with_suffix(".json").read_bytes()
    )

    return destination

def test_background_artifact_exists():

    assert EXPLANATION_BACKGROUND_PATH.is_file()


def test_background_metadata_exists():

    assert EXPLANATION_BACKGROUND_PATH.with_suffix(
        ".json"
    ).is_file()


def test_explainer_initialization(explainer):

    assert isinstance(
        explainer,
        ChurnExplainer
    )


def test_background_dimensions(explainer):

    assert explainer.background_data.shape == (
        100, 56
    )


def test_transformed_feature_count(explainer):

    assert len(explainer.feature_names) == 56


def test_background_feature_alignment(explainer):

    assert (

        explainer.background_data.columns.tolist()

        == explainer.feature_names
    )


def test_missing_background(
    predictor,
    tmp_path
):

    with pytest.raises(FileNotFoundError):

        ChurnExplainer(

            predictor=predictor,

            background_path=(
                tmp_path / "missing.csv"
            )
        )


def test_missing_background_metadata(
    predictor,
    copied_background
):

    copied_background.with_suffix(
        ".json"
    ).unlink()

    with pytest.raises(FileNotFoundError):

        ChurnExplainer(

            predictor=predictor,

            background_path=copied_background
        )


def test_corrupted_background(
    predictor,
    copied_background
):

    with copied_background.open("ab") as file:

        file.write(b"\ncorrupted")

    with pytest.raises(
        ValueError,
        match="integrity"
    ):

        ChurnExplainer(

            predictor=predictor,

            background_path=copied_background
        )


@pytest.mark.parametrize(

    "field,value",

    [

        ("model_version", "999.0.0"),
        ("model_sha256", "invalid_hash"),
        ("background_records", 999),
        ("transformed_feature_names", ["invalid"])

    ]
)
def test_invalid_background_metadata(
    predictor,
    copied_background,
    field,
    value
):

    metadata_path = copied_background.with_suffix(
        ".json"
    )

    metadata = json.loads(

        metadata_path.read_text(
            encoding="utf-8"
        )
    )

    metadata[field] = value

    metadata_path.write_text(

        json.dumps(metadata),

        encoding="utf-8"
    )

    with pytest.raises(ValueError):

        ChurnExplainer(

            predictor=predictor,

            background_path=copied_background
        )


def test_incompatible_shap_version(
    predictor,
    copied_background
):

    metadata_path = copied_background.with_suffix(
        ".json"
    )

    metadata = json.loads(

        metadata_path.read_text(
            encoding="utf-8"
        )
    )

    metadata["shap_version"] = "0.0.0"

    metadata_path.write_text(

        json.dumps(metadata),

        encoding="utf-8"
    )

    with pytest.raises(RuntimeError):

        ChurnExplainer(

            predictor=predictor,

            background_path=copied_background
        )


def test_invalid_background_schema(
    predictor,
    copied_background
):

    background = pd.read_csv(
        copied_background
    )

    background = background.drop(
        columns=background.columns[0]
    )

    background.to_csv(
        copied_background,
        index=False
    )

    metadata_path = copied_background.with_suffix(
        ".json"
    )

    metadata = json.loads(

        metadata_path.read_text(
            encoding="utf-8"
        )
    )

    metadata["background_sha256"] = (

        hashlib.sha256(

            copied_background.read_bytes()

        ).hexdigest()
    )

    metadata_path.write_text(

        json.dumps(metadata),

        encoding="utf-8"
    )

    with pytest.raises(
        ValueError,
        match="schema"
    ):

        ChurnExplainer(

            predictor=predictor,

            background_path=copied_background
        )


def test_batch_explanation_count(
    batch_explanations
):

    assert len(batch_explanations) == 10


def test_production_probability_consistency(
    predictor,
    customer_sample,
    batch_explanations
):

    expected = predictor.predict_probabilities(
        customer_sample
    )

    actual = np.array([

        result["churn_probability"]

        for result in batch_explanations
    ])

    np.testing.assert_allclose(

        actual,
        expected,
        rtol=0,
        atol=1e-12
    )


def test_production_classification_consistency(
    predictor,
    customer_sample,
    batch_explanations
):

    expected = predictor.predict_batch(
        customer_sample
    )["predicted_churn"].to_numpy()

    actual = np.array([

        result["predicted_churn"]

        for result in batch_explanations
    ])

    np.testing.assert_array_equal(
        actual,
        expected
    )


def test_grouped_contribution_count(
    batch_explanations
):

    for result in batch_explanations:

        assert len(

            result["all_feature_contributions"]

        ) == 26


def test_probability_reconstruction(
    batch_explanations
):

    for result in batch_explanations:

        log_odds = (

            result["reference_log_odds"]

            + sum(

                result[
                    "all_feature_contributions"
                ].values()
            )
        )

        np.testing.assert_allclose(

            expit(log_odds),

            result["churn_probability"],

            rtol=0,

            atol=EXPLANATION_PROBABILITY_TOLERANCE
        )


def test_reconstruction_error(
    batch_explanations
):

    for result in batch_explanations:

        assert (

            result["reconstruction_error"]

            <= EXPLANATION_PROBABILITY_TOLERANCE
        )


def test_model_version(
    predictor,
    batch_explanations
):

    for result in batch_explanations:

        assert result["model_version"] == (
            predictor.model_version
        )


def test_classification_threshold(
    predictor,
    batch_explanations
):

    for result in batch_explanations:

        assert result["classification_threshold"] == (
            predictor.threshold
        )


def test_contribution_unit(
    batch_explanations
):

    for result in batch_explanations:

        assert result["contribution_unit"] == (
            "calibrated_log_odds"
        )


def test_default_top_n(
    batch_explanations
):

    for result in batch_explanations:

        assert len(

            result["risk_increasing_factors"]

        ) <= EXPLANATION_TOP_N

        assert len(

            result["risk_decreasing_factors"]

        ) <= EXPLANATION_TOP_N


def test_custom_top_n(
    explainer,
    customer_sample
):

    result = explainer.explain_customer(

        customer_sample.iloc[0].to_dict(),

        top_n=2
    )

    assert len(
        result["risk_increasing_factors"]
    ) <= 2

    assert len(
        result["risk_decreasing_factors"]
    ) <= 2


def test_single_batch_consistency(
    explainer,
    customer_sample,
    batch_explanations
):

    single = explainer.explain_customer(

        customer_sample.iloc[0].to_dict()
    )

    batch = batch_explanations[0]

    np.testing.assert_allclose(

        single["churn_probability"],

        batch["churn_probability"],

        rtol=0,

        atol=1e-12
    )

    for feature, value in single[
        "all_feature_contributions"
    ].items():

        np.testing.assert_allclose(

            value,

            batch[
                "all_feature_contributions"
            ][feature],

            rtol=0,

            atol=1e-7
        )


def test_column_order_independence(
    explainer,
    customer_sample,
    batch_explanations
):

    reordered = customer_sample.loc[

        :,

        customer_sample.columns[::-1]
    ]

    results = explainer.explain_batch(
        reordered
    )

    for expected, actual in zip(

        batch_explanations,

        results
    ):

        for feature, value in expected[
            "all_feature_contributions"
        ].items():

            np.testing.assert_allclose(

                value,

                actual[
                    "all_feature_contributions"
                ][feature],

                rtol=0,

                atol=1e-7
            )


def test_input_not_modified(
    explainer,
    customer_sample
):

    original = customer_sample.copy(deep=True)

    explainer.explain_batch(
        customer_sample
    )

    pd.testing.assert_frame_equal(

        customer_sample,

        original
    )


def test_json_serialization(
    batch_explanations
):

    serialized = json.dumps(

        batch_explanations,

        allow_nan=False
    )

    assert json.loads(serialized) == (
        batch_explanations
    )


def test_empty_customer_data(
    explainer,
    customer_sample
):

    with pytest.raises(ValueError):

        explainer.explain_batch(
            customer_sample.iloc[:0]
        )


def test_invalid_batch_input(explainer):

    with pytest.raises(TypeError):

        explainer.explain_batch([])


def test_invalid_single_input(explainer):

    with pytest.raises(TypeError):

        explainer.explain_customer([])


def test_missing_customer_feature(
    explainer,
    customer_sample
):

    invalid = customer_sample.drop(
        columns="tenure"
    )

    with pytest.raises(ValueError):

        explainer.explain_batch(invalid)


def test_unexpected_customer_feature(
    explainer,
    customer_sample
):

    invalid = customer_sample.assign(
        unexpected_feature=1
    )

    with pytest.raises(ValueError):

        explainer.explain_batch(invalid)


def test_target_column_rejected(
    explainer,
    customer_sample
):

    invalid = customer_sample.assign(
        Churn="Yes"
    )

    with pytest.raises(ValueError):

        explainer.explain_batch(invalid)


def test_customer_id_rejected(
    explainer,
    customer_sample
):

    invalid = customer_sample.assign(
        customerID="TEST-001"
    )

    with pytest.raises(ValueError):

        explainer.explain_batch(invalid)


def test_invalid_top_n(
    explainer,
    customer_sample
):

    with pytest.raises(ValueError):

        explainer.explain_batch(

            customer_sample,

            top_n=0
        )


