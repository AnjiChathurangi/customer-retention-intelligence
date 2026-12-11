import numpy as np
import pandas as pd
import pytest

from sklearn.pipeline import Pipeline

from src.model_config import (
    ID_COLUMN,
    TARGET_COLUMN,
    FEATURE_SETS
)

from src.preprocessing import RAW_FEATURES

from src.model_training import (
    load_training_data,
    prepare_training_data,
    build_baseline_model_pipeline
)

@pytest.fixture(scope="module")
def training_df():
    return load_training_data()

@pytest.fixture(scope="module")
def prepared_data(training_df):
    return prepare_training_data(training_df)


def test_training_data_loaded(training_df):

    assert isinstance(training_df, pd.DataFrame)
    assert not training_df.empty


def test_training_data_shape(training_df):

    assert training_df.shape == (5634, 21)


def test_prepare_training_data(prepared_data):

    X, y = prepared_data

    assert X.shape == (5634, 19)
    assert len(y) == len(X)


def test_raw_feature_order(prepared_data):

    X, _ = prepared_data

    assert list(X.columns) == list(RAW_FEATURES)


def test_customer_id_excluded(prepared_data):

    X, _ = prepared_data

    assert ID_COLUMN not in X.columns


def test_target_excluded(prepared_data):

    X, _ = prepared_data

    assert TARGET_COLUMN not in X.columns


def test_binary_target_encoding(prepared_data):

    _, y = prepared_data

    assert set(y.unique()) == {0, 1}


def test_target_index_alignment(prepared_data):

    X, y = prepared_data

    assert X.index.equals(y.index)


def test_missing_target_rejected(training_df):

    invalid_df = training_df.drop(
        columns=[TARGET_COLUMN]
    )

    with pytest.raises(ValueError):

        prepare_training_data(invalid_df)


def test_invalid_target_rejected(training_df):

    invalid_df = training_df.copy()

    invalid_df.loc[
        invalid_df.index[0],
        TARGET_COLUMN
    ] = "Unknown"

    with pytest.raises(ValueError):

        prepare_training_data(invalid_df)


def test_missing_target_value_rejected(training_df):

    invalid_df = training_df.copy()

    invalid_df.loc[
        invalid_df.index[0],
        TARGET_COLUMN
    ] = None

    with pytest.raises(ValueError):

        prepare_training_data(invalid_df)


def test_prepare_does_not_modify_input(training_df):

    original = training_df.copy(deep=True)

    prepare_training_data(training_df)

    pd.testing.assert_frame_equal(
        training_df,
        original
    )


@pytest.mark.parametrize(
    "model_name",
    [
        "dummy",
        "logistic_regression",
        "decision_tree"
    ]
)
def test_model_pipeline_creation(model_name):

    pipeline = build_baseline_model_pipeline(
        model_name=model_name,
        feature_set="baseline"
    )

    assert isinstance(pipeline, Pipeline)


def test_invalid_model_rejected():

    with pytest.raises(ValueError):

        build_baseline_model_pipeline(
            model_name="invalid_model",
            feature_set="baseline"
        )


def test_invalid_feature_set_rejected():

    with pytest.raises(ValueError):

        build_baseline_model_pipeline(
            model_name="logistic_regression",
            feature_set="invalid"
        )


@pytest.mark.parametrize(
    "feature_set",
    FEATURE_SETS
)
def test_logistic_pipeline_predictions(
    prepared_data,
    feature_set
):

    X, y = prepared_data

    pipeline = build_baseline_model_pipeline(
        model_name="logistic_regression",
        feature_set=feature_set
    )

    pipeline.fit(X, y)

    predictions = pipeline.predict(
        X.iloc[:20]
    )

    probabilities = pipeline.predict_proba(
        X.iloc[:20]
    )

    assert predictions.shape == (20,)
    assert probabilities.shape == (20, 2)

    assert set(
        predictions
    ).issubset({0, 1})

    assert np.all(
        (probabilities >= 0)
        & (probabilities <= 1)
    )

    np.testing.assert_allclose(
        probabilities.sum(axis=1),
        np.ones(20)
    )


@pytest.mark.parametrize(
    "model_name",
    [
        "logistic_regression",
        "decision_tree"
    ]
)
def test_balanced_class_weight(model_name):

    pipeline = build_baseline_model_pipeline(
        model_name=model_name,
        feature_set="baseline",
        class_weight="balanced"
    )

    classifier = pipeline.steps[-1][1]

    assert classifier.class_weight == "balanced"