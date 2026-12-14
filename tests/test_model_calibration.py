import numpy as np
import pytest

from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline

from src.model_config import (
    RANDOM_STATE,
    CALIBRATION_N_SPLITS
)

from src.model_training import (
    load_training_data,
    prepare_training_data,
    build_baseline_model_pipeline
)

from src.model_calibration import (
    build_calibration_splitter,
    build_calibrated_model,
    evaluate_probability_quality,
    generate_calibrated_oof_predictions
)


@pytest.fixture(scope="module")
def calibration_sample():

    df = load_training_data()

    sample = (
        df.groupby("Churn", group_keys=False)
        .sample(
            n=40,
            random_state=RANDOM_STATE
        )
        .reset_index(drop=True)
    )

    return prepare_training_data(sample)


def test_calibration_splitter():

    splitter = build_calibration_splitter()

    assert splitter.n_splits == CALIBRATION_N_SPLITS

    assert splitter.shuffle

    assert splitter.random_state == RANDOM_STATE


@pytest.mark.parametrize(
    "method",
    ["uncalibrated", "sigmoid", "isotonic"]
)
def test_calibration_builder(method):

    pipeline = build_baseline_model_pipeline(
        "logistic_regression"
    )

    model = build_calibrated_model(
        pipeline,
        method
    )

    assert model is not pipeline

    if method == "uncalibrated":

        assert isinstance(model, Pipeline)

    else:

        assert isinstance(
            model,
            CalibratedClassifierCV
        )

        assert model.method == method

        assert model.ensemble is False


def test_invalid_calibration_method():

    pipeline = build_baseline_model_pipeline(
        "logistic_regression"
    )

    with pytest.raises(ValueError):

        build_calibrated_model(
            pipeline,
            "invalid"
        )


def test_perfect_probability_quality():

    metrics = evaluate_probability_quality(
        [0, 0, 1, 1],
        [0.0, 0.0, 1.0, 1.0]
    )

    assert metrics["brier_score"] == 0

    assert metrics["roc_auc"] == 1

    assert metrics["average_precision"] == 1

    assert metrics["log_loss"] < 1e-10


@pytest.mark.parametrize(
    "probabilities",
    [
        [-0.1, 0.8],
        [0.2, 1.1],
        [np.nan, 0.8],
        [0.2, np.inf],
        [0.2]
    ]
)
def test_invalid_probabilities(probabilities):

    with pytest.raises(ValueError):

        evaluate_probability_quality(
            [0, 1],
            probabilities
        )


@pytest.mark.parametrize(
    "method",
    ["uncalibrated", "sigmoid", "isotonic"]
)
def test_calibrated_oof_predictions(
    method,
    calibration_sample
):

    X, y = calibration_sample

    pipeline = build_baseline_model_pipeline(
        "logistic_regression"
    )

    predictions = generate_calibrated_oof_predictions(
        model_pipeline=pipeline,
        X=X,
        y=y,
        method=method
    )

    assert len(predictions) == len(X)

    assert predictions.index.equals(X.index)

    assert predictions[
        "churn_probability"
    ].between(0, 1).all()

    assert np.array_equal(
        predictions["actual"],
        y.to_numpy()
    )

