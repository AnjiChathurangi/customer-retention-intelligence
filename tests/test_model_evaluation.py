import numpy as np
import pytest

from src.model_config import (
    N_SPLITS,
    CLASSIFICATION_THRESHOLD
)

from src.model_training import (
    load_training_data,
    prepare_training_data,
    build_baseline_model_pipeline
)

from src.model_evaluation import (
    evaluate_predictions,
    evaluate_model_cv,
    summarize_cv_results,
    generate_oof_predictions
)


@pytest.fixture
def example_predictions():

    y_true = np.array([
        0, 0, 0, 0, 0,
        1, 1, 1, 1, 1
    ])

    y_probability = np.array([
        0.10, 0.20, 0.30, 0.40, 0.60,
        0.40, 0.60, 0.70, 0.80, 0.90
    ])

    y_pred = (
        y_probability >= CLASSIFICATION_THRESHOLD
    ).astype(int)

    return y_true, y_pred, y_probability


@pytest.fixture(scope="module")
def prepared_data():

    return prepare_training_data(
        load_training_data()
    )


@pytest.fixture(scope="module")
def cv_results(prepared_data):

    X, y = prepared_data

    pipeline = build_baseline_model_pipeline(
        model_name="dummy",
        feature_set="baseline"
    )

    return evaluate_model_cv(
        model_pipeline=pipeline,
        X=X,
        y=y,
        model_name="dummy",
        feature_set="baseline",
        imbalance_strategy="none"
    )


@pytest.fixture(scope="module")
def oof_predictions(prepared_data):

    X, y = prepared_data

    pipeline = build_baseline_model_pipeline(
        model_name="logistic_regression",
        feature_set="baseline"
    )

    return generate_oof_predictions(
        model_pipeline=pipeline,
        X=X,
        y=y
    )


def test_evaluation_metrics(example_predictions):

    y_true, y_pred, y_probability = (
        example_predictions
    )

    metrics = evaluate_predictions(
        y_true=y_true,
        y_pred=y_pred,
        y_probability=y_probability
    )

    for metric in [
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "specificity",
        "f1"
    ]:

        assert metrics[metric] == pytest.approx(0.8)


def test_confusion_matrix_counts(example_predictions):

    y_true, y_pred, y_probability = (
        example_predictions
    )

    metrics = evaluate_predictions(
        y_true=y_true,
        y_pred=y_pred,
        y_probability=y_probability
    )

    assert metrics["true_negatives"] == 4
    assert metrics["false_positives"] == 1
    assert metrics["false_negatives"] == 1
    assert metrics["true_positives"] == 4


def test_probability_metrics_perfect_classifier():

    y_true = np.array([0, 0, 1, 1])

    y_pred = np.array([0, 0, 1, 1])

    y_probability = np.array([
        0.1, 0.2, 0.8, 0.9
    ])

    metrics = evaluate_predictions(
        y_true=y_true,
        y_pred=y_pred,
        y_probability=y_probability
    )

    assert metrics["roc_auc"] == pytest.approx(1.0)

    assert metrics[
        "average_precision"
    ] == pytest.approx(1.0)


def test_no_positive_predictions():

    y_true = np.array([0, 0, 1, 1])

    y_pred = np.zeros(4, dtype=int)

    y_probability = np.zeros(4)

    metrics = evaluate_predictions(
        y_true=y_true,
        y_pred=y_pred,
        y_probability=y_probability
    )

    assert metrics["precision"] == 0
    assert metrics["recall"] == 0
    assert metrics["f1"] == 0

    assert metrics["roc_auc"] == pytest.approx(0.5)

    assert metrics[
        "average_precision"
    ] == pytest.approx(0.5)


def test_cv_fold_count(cv_results):

    assert len(cv_results) == N_SPLITS


def test_cv_unique_folds(cv_results):

    assert cv_results["fold"].nunique() == N_SPLITS


def test_cv_no_missing_values(cv_results):

    assert not cv_results.isna().any().any()


def test_dummy_cv_recall(cv_results):

    assert (
        cv_results["test_recall"] == 0
    ).all()


def test_dummy_cv_roc_auc(cv_results):

    np.testing.assert_allclose(
        cv_results["test_roc_auc"],
        0.5
    )


def test_cv_summary(cv_results):

    summary = summarize_cv_results(cv_results)

    assert len(summary) == 1

    assert summary.iloc[0][
        "model"
    ] == "dummy"

    assert summary.iloc[0][
        "test_roc_auc_mean"
    ] == pytest.approx(0.5)


def test_oof_row_count(
    oof_predictions,
    prepared_data
):

    X, _ = prepared_data

    assert len(oof_predictions) == len(X)


def test_oof_index_alignment(
    oof_predictions,
    prepared_data
):

    X, _ = prepared_data

    assert oof_predictions.index.equals(X.index)


def test_oof_target_alignment(
    oof_predictions,
    prepared_data
):

    _, y = prepared_data

    np.testing.assert_array_equal(
        oof_predictions["actual"].to_numpy(),
        y.to_numpy()
    )


def test_oof_no_missing_predictions(
    oof_predictions
):

    assert not (
        oof_predictions.isna().any().any()
    )


def test_oof_probability_range(
    oof_predictions
):

    assert oof_predictions[
        "churn_probability"
    ].between(0, 1).all()


def test_oof_threshold_consistency(
    oof_predictions
):

    expected = (
        oof_predictions["churn_probability"]
        >= CLASSIFICATION_THRESHOLD
    ).astype(int)

    np.testing.assert_array_equal(
        oof_predictions["predicted"],
        expected
    )