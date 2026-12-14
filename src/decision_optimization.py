import numpy as np
import pandas as pd

from src.model_config import (
    THRESHOLD_MIN,
    THRESHOLD_MAX,
    THRESHOLD_STEP,
    CHURN_LOSS,
    RETENTION_CONTACT_COST,
    RETENTION_SUCCESS_RATE,
    RETENTION_CAPACITY
)

from src.model_evaluation import (
    evaluate_predictions
)

from src.model_calibration import (
    evaluate_probability_quality
)

def build_threshold_grid():
    """
    Generate classification thresholds.
    """

    return np.round(
        np.arange(
            THRESHOLD_MIN,
            THRESHOLD_MAX + THRESHOLD_STEP / 2,
            THRESHOLD_STEP
        ),
        decimals=6
    )

def evaluate_business_outcome(
    true_positives,
    false_positives,
    false_negatives,
    true_negatives,
    churn_loss=CHURN_LOSS,
    contact_cost=RETENTION_CONTACT_COST,
    success_rate=RETENTION_SUCCESS_RATE
):
    """
    Estimate retention campaign costs and savings.
    """

    counts = np.asarray([
        true_positives,
        false_positives,
        false_negatives,
        true_negatives
    ], dtype=float)

    if (
        not np.isfinite(counts).all()
        or (counts < 0).any()
        or (counts % 1 != 0).any()
        or counts.sum() == 0
    ):

        raise ValueError(
            "Confusion counts must be non-negative integers."
        )

    if (
        not np.isfinite(churn_loss)
        or not np.isfinite(contact_cost)
        or churn_loss < 0
        or contact_cost < 0
    ):

        raise ValueError(
            "Costs must be finite and non-negative."
        )

    if not 0 <= success_rate <= 1:

        raise ValueError(
            "Success rate must be between 0 and 1."
        )

    total_customers = counts.sum()

    customers_flagged = (
        true_positives + false_positives
    )

    actual_churn_customers = (
        true_positives + false_negatives
    )

    expected_retained_customers = (
        true_positives * success_rate
    )

    campaign_cost = (
        customers_flagged * contact_cost
    )

    remaining_churn_loss = (
        actual_churn_customers
        - expected_retained_customers
    ) * churn_loss

    total_cost = (
        campaign_cost + remaining_churn_loss
    )

    no_action_cost = (
        actual_churn_customers * churn_loss
    )

    net_savings = (
        no_action_cost - total_cost
    )

    return {
        "customers_flagged": customers_flagged,

        "flagged_percentage":
            customers_flagged / total_customers * 100,

        "expected_retained_customers":
            expected_retained_customers,

        "campaign_cost": campaign_cost,

        "remaining_churn_loss":
            remaining_churn_loss,

        "total_cost": total_cost,

        "no_action_cost": no_action_cost,

        "net_savings": net_savings,

        "roi": (
            net_savings / campaign_cost
            if campaign_cost > 0
            else np.nan
        )
    }

def evaluate_thresholds(
    y_true,
    y_probability,
    thresholds=None,
    churn_loss=CHURN_LOSS,
    contact_cost=RETENTION_CONTACT_COST,
    success_rate=RETENTION_SUCCESS_RATE
):
    """
    Evaluate classification and business metrics
    across multiple probability thresholds.
    """

    evaluate_probability_quality(
        y_true,
        y_probability
    )

    probabilities = np.asarray(
        y_probability,
        dtype=float
    )

    if thresholds is None:

        thresholds = build_threshold_grid()

    thresholds = np.asarray(
        thresholds,
        dtype=float
    )

    if (
        thresholds.ndim != 1
        or len(thresholds) == 0
        or not np.isfinite(thresholds).all()
        or (thresholds < 0).any()
        or (thresholds > 1).any()
    ):

        raise ValueError(
            "Thresholds must be between 0 and 1."
        )

    records = []

    for threshold in thresholds:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        metrics = evaluate_predictions(
            y_true=y_true,
            y_pred=predictions,
            y_probability=probabilities
        )

        business_metrics = evaluate_business_outcome(
            true_positives=metrics["true_positives"],
            false_positives=metrics["false_positives"],
            false_negatives=metrics["false_negatives"],
            true_negatives=metrics["true_negatives"],
            churn_loss=churn_loss,
            contact_cost=contact_cost,
            success_rate=success_rate
        )

        records.append({
            "threshold": threshold,
            **metrics,
            **business_metrics
        })

    return pd.DataFrame(records)

def select_optimal_threshold(
    threshold_results,
    objective="f1",
    capacity=None
):
    """
    Select a threshold according to a
    classification or business objective.
    """

    supported_objectives = (
        "f1",
        "balanced_accuracy",
        "net_savings",
        "total_cost"
    )

    if objective not in supported_objectives:

        raise ValueError(
            f"Unsupported objective: {objective}"
        )

    candidates = threshold_results.copy()

    if capacity is not None:

        if not 0 <= capacity <= 1:

            raise ValueError(
                "Capacity must be between 0 and 1."
            )

        candidates = candidates[
            candidates["flagged_percentage"]
            <= capacity * 100
        ]

    if candidates.empty:

        raise ValueError(
            "No thresholds satisfy the constraints."
        )

    ascending = objective == "total_cost"

    return (
        candidates.sort_values(
            [objective, "threshold"],
            ascending=[ascending, False]
        )
        .iloc[0]
        .copy()
    )

def prioritize_customers(
    y_probability,
    capacity=RETENTION_CAPACITY,
    churn_loss=CHURN_LOSS,
    contact_cost=RETENTION_CONTACT_COST,
    success_rate=RETENTION_SUCCESS_RATE
):
    """
    Select customers with positive expected benefit,
    subject to a maximum campaign capacity.
    """

    probabilities = np.asarray(
        y_probability,
        dtype=float
    )

    if (
        probabilities.ndim != 1
        or len(probabilities) == 0
        or not np.isfinite(probabilities).all()
        or (probabilities < 0).any()
        or (probabilities > 1).any()
    ):

        raise ValueError(
            "Invalid churn probabilities."
        )

    if not 0 <= capacity <= 1:

        raise ValueError(
            "Capacity must be between 0 and 1."
        )

    if not 0 <= success_rate <= 1:

        raise ValueError(
            "Success rate must be between 0 and 1."
        )

    if (
        not np.isfinite(churn_loss)
        or not np.isfinite(contact_cost)
        or churn_loss < 0
        or contact_cost < 0
    ):

        raise ValueError(
            "Costs must be finite and non-negative."
        )

    expected_benefit = (
        probabilities
        * success_rate
        * churn_loss
        - contact_cost
    )

    maximum_contacts = int(
        np.floor(
            len(probabilities) * capacity
        )
    )

    ranked_indices = np.argsort(
        -expected_benefit,
        kind="stable"
    )

    eligible_indices = ranked_indices[
        expected_benefit[ranked_indices] > 0
    ]

    selected_indices = eligible_indices[
        :maximum_contacts
    ]

    selected = np.zeros(
        len(probabilities),
        dtype=int
    )

    selected[selected_indices] = 1

    return pd.DataFrame({
        "churn_probability": probabilities,
        "expected_net_benefit": expected_benefit,
        "selected_for_retention": selected
    })

