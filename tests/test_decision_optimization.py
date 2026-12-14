import numpy as np
import pytest

from src.decision_optimization import (
    build_threshold_grid,
    evaluate_business_outcome,
    evaluate_thresholds,
    select_optimal_threshold,
    prioritize_customers
)


@pytest.fixture
def sample_predictions():

    return (
        np.array([0, 0, 1, 1, 0, 1]),
        np.array([0.1, 0.4, 0.6, 0.9, 0.3, 0.45])
    )


def test_threshold_grid():

    thresholds = build_threshold_grid()

    assert len(thresholds) == 99

    assert np.isclose(thresholds[0], 0.01)

    assert np.isclose(thresholds[-1], 0.99)


def test_business_outcome():

    result = evaluate_business_outcome(
        true_positives=10,
        false_positives=5,
        false_negatives=10,
        true_negatives=75,
        churn_loss=300,
        contact_cost=10,
        success_rate=0.30
    )

    assert result["customers_flagged"] == 15

    assert result["campaign_cost"] == 150

    assert result["expected_retained_customers"] == 3

    assert result["no_action_cost"] == 6000

    assert result["total_cost"] == 5250

    assert result["net_savings"] == 750

    assert result["roi"] == 5


def test_no_contact_business_outcome():

    result = evaluate_business_outcome(
        true_positives=0,
        false_positives=0,
        false_negatives=10,
        true_negatives=90
    )

    assert result["campaign_cost"] == 0

    assert result["net_savings"] == 0

    assert np.isnan(result["roi"])


@pytest.mark.parametrize(
    "success_rate",
    [-0.1, 1.1, np.nan]
)
def test_invalid_success_rate(success_rate):

    with pytest.raises(ValueError):

        evaluate_business_outcome(
            10, 5, 10, 75,
            success_rate=success_rate
        )


def test_threshold_evaluation(sample_predictions):

    y, probabilities = sample_predictions

    results = evaluate_thresholds(
        y,
        probabilities,
        thresholds=[0.3, 0.5, 0.7]
    )

    assert len(results) == 3

    assert results[
        "customers_flagged"
    ].is_monotonic_decreasing

    assert results[
        "recall"
    ].is_monotonic_decreasing


@pytest.mark.parametrize(
    "objective",
    [
        "f1",
        "balanced_accuracy",
        "net_savings",
        "total_cost"
    ]
)
def test_threshold_selection(
    objective,
    sample_predictions
):

    y, probabilities = sample_predictions

    results = evaluate_thresholds(
        y,
        probabilities
    )

    selected = select_optimal_threshold(
        results,
        objective=objective
    )

    expected = (
        results[objective].min()
        if objective == "total_cost"
        else results[objective].max()
    )

    assert np.isclose(
        selected[objective],
        expected
    )


def test_capacity_constrained_threshold(
    sample_predictions
):

    y, probabilities = sample_predictions

    results = evaluate_thresholds(
        y,
        probabilities
    )

    selected = select_optimal_threshold(
        results,
        objective="net_savings",
        capacity=0.30
    )

    assert selected[
        "flagged_percentage"
    ] <= 30


def test_invalid_threshold_objective(
    sample_predictions
):

    y, probabilities = sample_predictions

    results = evaluate_thresholds(
        y,
        probabilities
    )

    with pytest.raises(ValueError):

        select_optimal_threshold(
            results,
            objective="invalid"
        )


def test_customer_prioritization():

    result = prioritize_customers(
        [0.1, 0.8, 0.6, 0.9, 0.3],
        capacity=0.40
    )

    assert result[
        "selected_for_retention"
    ].sum() == 2

    assert result[
        "selected_for_retention"
    ].tolist() == [0, 1, 0, 1, 0]


def test_zero_campaign_capacity():

    result = prioritize_customers(
        [0.8, 0.9],
        capacity=0
    )

    assert result[
        "selected_for_retention"
    ].sum() == 0


def test_unprofitable_customers():

    result = prioritize_customers(
        [0.1, 0.2, 0.3],
        capacity=1.0,
        churn_loss=100,
        contact_cost=50,
        success_rate=0.10
    )

    assert result[
        "selected_for_retention"
    ].sum() == 0


def test_prioritization_tie_breaking():

    result = prioritize_customers(
        [0.8, 0.8, 0.8],
        capacity=0.5
    )

    assert result[
        "selected_for_retention"
    ].tolist() == [1, 0, 0]


@pytest.mark.parametrize(
    "capacity",
    [-0.1, 1.1, np.nan]
)
def test_invalid_capacity(capacity):

    with pytest.raises(ValueError):

        prioritize_customers(
            [0.2, 0.8],
            capacity=capacity
        )