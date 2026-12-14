import json

import numpy as np
import pandas as pd
import pytest

from src.prediction import ChurnPredictor

from src.model_config import (
    FINAL_MODEL_PATH,
    FINAL_METADATA_PATH
)

from src.model_training import (
    load_training_data,
    prepare_training_data
)


@pytest.fixture(scope="module")
def predictor():

    return ChurnPredictor()


@pytest.fixture(scope="module")
def customer_sample():

    train_df = load_training_data()

    sample_df = train_df.sample(
        n=20,
        random_state=42
    )

    X_sample, _ = prepare_training_data(
        sample_df
    )

    return X_sample


@pytest.fixture
def metadata_copy():

    with FINAL_METADATA_PATH.open(
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


def test_model_artifact_exists():

    assert FINAL_MODEL_PATH.is_file()


def test_metadata_exists():

    assert FINAL_METADATA_PATH.is_file()


def test_predictor_initialization(predictor):

    assert predictor.model_version == "1.0.0"

    assert predictor.threshold == 0.35

    assert len(predictor.feature_names) == 19


def test_model_classes(predictor):

    np.testing.assert_array_equal(
        predictor.model.classes_,
        [0, 1]
    )


def test_missing_model_rejected(tmp_path):

    with pytest.raises(FileNotFoundError):

        ChurnPredictor(
            model_path=tmp_path / "missing.joblib"
        )


def test_missing_metadata_rejected(tmp_path):

    with pytest.raises(FileNotFoundError):

        ChurnPredictor(
            metadata_path=tmp_path / "missing.json"
        )


def test_corrupted_model_rejected(tmp_path):

    corrupted_path = (
        tmp_path / "corrupted.joblib"
    )

    corrupted_path.write_bytes(
        b"invalid model artifact"
    )

    with pytest.raises(
        ValueError,
        match="integrity"
    ):

        ChurnPredictor(
            model_path=corrupted_path
        )

def test_missing_metadata_field_rejected(
    tmp_path,
    metadata_copy
):

    metadata_copy.pop(
        "classification_threshold"
    )

    metadata_path = tmp_path / "metadata.json"

    metadata_path.write_text(
        json.dumps(metadata_copy),
        encoding="utf-8"
    )

    with pytest.raises(ValueError):

        ChurnPredictor(
            metadata_path=metadata_path
        )


@pytest.mark.parametrize(
    "invalid_threshold",
    [-0.1, 1.1, float("nan")]
)
def test_invalid_threshold_rejected(
    tmp_path,
    metadata_copy,
    invalid_threshold
):

    metadata_copy[
        "classification_threshold"
    ] = invalid_threshold

    metadata_path = tmp_path / "metadata.json"

    metadata_path.write_text(
        json.dumps(metadata_copy),
        encoding="utf-8"
    )

    with pytest.raises(ValueError):

        ChurnPredictor(
            metadata_path=metadata_path
        )


def test_invalid_feature_schema_rejected(
    tmp_path,
    metadata_copy
):

    metadata_copy[
        "raw_feature_names"
    ] = ["invalid_feature"]

    metadata_path = tmp_path / "metadata.json"

    metadata_path.write_text(
        json.dumps(metadata_copy),
        encoding="utf-8"
    )

    with pytest.raises(ValueError):

        ChurnPredictor(
            metadata_path=metadata_path
        )


def test_incompatible_version_rejected(
    tmp_path,
    metadata_copy
):

    metadata_copy["software_versions"][
        "scikit-learn"
    ] = "0.0.0"

    metadata_path = tmp_path / "metadata.json"

    metadata_path.write_text(
        json.dumps(metadata_copy),
        encoding="utf-8"
    )

    with pytest.raises(RuntimeError):

        ChurnPredictor(
            metadata_path=metadata_path
        )

def test_probability_shape(
    predictor,
    customer_sample
):

    probabilities = (
        predictor.predict_probabilities(
            customer_sample
        )
    )

    assert probabilities.shape == (20,)


def test_probability_range(
    predictor,
    customer_sample
):

    probabilities = (
        predictor.predict_probabilities(
            customer_sample
        )
    )

    assert np.isfinite(probabilities).all()

    assert (
        (probabilities >= 0)
        &
        (probabilities <= 1)
    ).all()


def test_batch_prediction_shape(
    predictor,
    customer_sample
):

    results = predictor.predict_batch(
        customer_sample
    )

    assert results.shape == (20, 5)


def test_classification_threshold(
    predictor,
    customer_sample
):

    results = predictor.predict_batch(
        customer_sample
    )

    expected = (
        results["churn_probability"]
        >= predictor.threshold
    ).astype(int)

    np.testing.assert_array_equal(

        results["predicted_churn"],

        expected
    )


def test_prediction_labels(
    predictor,
    customer_sample
):

    results = predictor.predict_batch(
        customer_sample
    )

    expected_labels = np.where(

        results["predicted_churn"] == 1,

        "Churn",

        "No Churn"
    )

    np.testing.assert_array_equal(

        results["prediction_label"],

        expected_labels
    )


def test_model_version_output(
    predictor,
    customer_sample
):

    results = predictor.predict_batch(
        customer_sample
    )

    assert results[
        "model_version"
    ].eq("1.0.0").all()


def test_index_preservation(
    predictor,
    customer_sample
):

    results = predictor.predict_batch(
        customer_sample
    )

    assert results.index.equals(
        customer_sample.index
    )


def test_input_not_modified(
    predictor,
    customer_sample
):

    original = customer_sample.copy(
        deep=True
    )

    predictor.predict_batch(
        customer_sample
    )

    pd.testing.assert_frame_equal(

        customer_sample,

        original
    )

def test_single_customer_prediction(
    predictor,
    customer_sample
):

    customer = customer_sample.iloc[0].to_dict()

    result = predictor.predict_customer(
        customer
    )

    assert isinstance(result, dict)

    assert len(result) == 5

    assert isinstance(
        result["churn_probability"],
        float
    )

    assert isinstance(
        result["predicted_churn"],
        int
    )


def test_single_batch_consistency(
    predictor,
    customer_sample
):

    customer = customer_sample.iloc[0].to_dict()

    single_result = predictor.predict_customer(
        customer
    )

    batch_result = predictor.predict_batch(
        customer_sample
    ).iloc[0]

    assert np.isclose(

        single_result["churn_probability"],

        batch_result["churn_probability"]
    )

    assert (
        single_result["predicted_churn"]
        ==
        batch_result["predicted_churn"]
    )


def test_prediction_reproducibility(
    predictor,
    customer_sample
):

    first = predictor.predict_probabilities(
        customer_sample
    )

    second = predictor.predict_probabilities(
        customer_sample
    )

    np.testing.assert_allclose(

        first,

        second,

        rtol=0,

        atol=1e-12
    )


def test_column_order_independence(
    predictor,
    customer_sample
):

    original = predictor.predict_probabilities(
        customer_sample
    )

    reordered = customer_sample.loc[
        :,
        customer_sample.columns[::-1]
    ]

    reordered_probabilities = (
        predictor.predict_probabilities(
            reordered
        )
    )

    np.testing.assert_allclose(

        original,

        reordered_probabilities,

        rtol=0,

        atol=1e-12
    )


def test_empty_dataframe_rejected(
    predictor,
    customer_sample
):

    with pytest.raises(ValueError):

        predictor.predict_batch(
            customer_sample.iloc[:0]
        )


def test_non_dataframe_rejected(predictor):

    with pytest.raises(TypeError):

        predictor.predict_batch(
            [1, 2, 3]
        )


def test_missing_feature_rejected(
    predictor,
    customer_sample
):

    invalid_data = customer_sample.drop(
        columns=["tenure"]
    )

    with pytest.raises(
        ValueError,
        match="Missing features"
    ):

        predictor.predict_batch(
            invalid_data
        )


def test_unexpected_feature_rejected(
    predictor,
    customer_sample
):

    invalid_data = customer_sample.assign(
        unexpected_feature=1
    )

    with pytest.raises(
        ValueError,
        match="Unexpected features"
    ):

        predictor.predict_batch(
            invalid_data
        )


def test_duplicate_columns_rejected(
    predictor,
    customer_sample
):

    invalid_data = pd.concat(

        [
            customer_sample,
            customer_sample[["tenure"]]
        ],

        axis=1
    )

    with pytest.raises(
        ValueError,
        match="Duplicate"
    ):

        predictor.predict_batch(
            invalid_data
        )


def test_invalid_customer_type_rejected(
    predictor
):

    with pytest.raises(TypeError):

        predictor.predict_customer(
            ["invalid"]
        )


def test_target_leakage_rejected(
    predictor,
    customer_sample
):

    invalid_data = customer_sample.assign(
        Churn="Yes"
    )

    with pytest.raises(ValueError):

        predictor.predict_batch(
            invalid_data
        )


def test_customer_id_rejected(
    predictor,
    customer_sample
):

    invalid_data = customer_sample.assign(
        customerID="1234-ABCDE"
    )

    with pytest.raises(ValueError):

        predictor.predict_batch(
            invalid_data
        )


