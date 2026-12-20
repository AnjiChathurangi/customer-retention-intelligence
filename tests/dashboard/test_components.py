"""Tests for dashboard visualization components."""

import pandas as pd
import pytest

from dashboard.components.charts import (
    churn_distribution_chart,
    customer_risk_chart,
    feature_importance_chart,
    probability_gauge,
    local_contribution_chart,
    campaign_cost_chart,
)

from dashboard.views.retention import (
    get_campaign_batch_id,
)


def test_churn_distribution_chart():

    figure = churn_distribution_chart(
        1869,
        5174,
    )

    assert list(figure.data[0].values) == [
        1869,
        5174,
    ]

    assert figure.data[0].hole == 0.65


def test_customer_risk_chart():

    dataframe = pd.DataFrame({
        "customer_id": ["A", "B"],
        "churn_probability": [0.8, 0.6],
    })

    figure = customer_risk_chart(dataframe)

    assert len(figure.data) >= 1

    assert list(figure.layout.xaxis.range) == [
        0,
        1,
    ]


def test_feature_importance_chart():

    dataframe = pd.DataFrame({
        "display_name": ["Contract", "Tenure"],
        "mean_absolute_contribution": [0.8, 0.5],
    })

    figure = feature_importance_chart(dataframe)

    assert len(figure.data) >= 1


@pytest.mark.parametrize(
    "probability",
    [0.0, 0.2, 0.35, 0.8, 1.0],
)
def test_probability_gauge(probability):

    figure = probability_gauge(
        probability,
        threshold=0.35,
    )

    indicator = figure.data[0]

    assert indicator.value == pytest.approx(
        probability * 100
    )

    assert indicator.gauge.threshold.value == 35


def test_local_contribution_chart():

    contributions = {
        "Contract": 0.8,
        "tenure": -0.5,
        "TechSupport": 0.0,
    }

    figure = local_contribution_chart(
        contributions
    )

    directions = {
        trace.name
        for trace in figure.data
    }

    assert directions == {
        "Risk increasing",
        "Risk decreasing",
        "Neutral",
    }


def test_campaign_cost_chart():

    figure = campaign_cost_chart(
        no_action_cost=112200,
        campaign_total_cost=94010,
    )

    values = [
        value
        for trace in figure.data
        for value in trace.y
    ]

    assert sorted(values) == [
        94010,
        112200,
    ]


@pytest.mark.parametrize(
    "description,expected",
    [
        (
            "Retention plan generated from prediction batch 6.",
            6,
        ),
        (
            "Retention plan generated from prediction batch 123.",
            123,
        ),
        (None, None),
        ("", None),
        ("Unknown campaign source", None),
    ],
)
def test_campaign_batch_identification(
    description,
    expected,
):

    campaign = {
        "description": description
    }

    assert get_campaign_batch_id(
        campaign
    ) == expected