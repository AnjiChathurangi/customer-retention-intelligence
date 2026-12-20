"""Automated tests for customer risk analytics."""

import pytest

from streamlit.testing.v1 import AppTest

from dashboard.api_client import (
    RetentionAPIClient,
    APIClientError,
)


@pytest.fixture
def batch_response():

    return {
        "total": 2,
        "batches": [
            {
                "id": 1,
                "batch_name": "Small batch",
                "successful_records": 10,
            },
            {
                "id": 2,
                "batch_name": "Historical batch",
                "successful_records": 100,
            },
        ],
    }


@pytest.fixture
def batch_overview():

    return {
        "total_predictions": 100,
        "predicted_churners": 30,
        "predicted_non_churners": 70,
        "average_churn_probability": 0.32,
    }


@pytest.fixture
def risk_records():

    return [
        {
            "customer_id": "TEST-001",
            "prediction_id": 101,
            "tenure": 1,
            "contract": "Month-to-month",
            "internet_service": "Fiber optic",
            "monthly_charges": "85.50",
            "churn_probability": 0.85,
            "predicted_churn": 1,
            "model_version": "1.0.0",
        },
        {
            "customer_id": "TEST-002",
            "prediction_id": 102,
            "tenure": 12,
            "contract": "Month-to-month",
            "internet_service": "Fiber optic",
            "monthly_charges": "75.00",
            "churn_probability": 0.60,
            "predicted_churn": 1,
            "model_version": "1.0.0",
        },
    ]


@pytest.fixture
def risk_factors():

    return [
        {
            "feature_name": "tenure",
            "display_name": "Customer tenure",
            "mean_absolute_contribution": 0.40,
            "mean_contribution": 0.25,
            "risk_increasing_count": 20,
            "explanation_method": (
                "tree_path_dependent"
            ),
            "explanation_version": "1.1.0",
        },
        {
            "feature_name": "Contract",
            "display_name": "Contract type",
            "mean_absolute_contribution": 0.65,
            "mean_contribution": 0.35,
            "risk_increasing_count": 25,
            "explanation_method": (
                "tree_path_dependent"
            ),
            "explanation_version": "1.1.0",
        },
        {
            "feature_name": "tenure",
            "display_name": "Customer tenure",
            "mean_absolute_contribution": 0.50,
            "mean_contribution": 0.30,
            "risk_increasing_count": 20,
            "explanation_method": "interventional",
            "explanation_version": "1.0.0",
        },
    ]


@pytest.fixture
def risk_backend(
    monkeypatch,
    batch_response,
    batch_overview,
    risk_records,
    risk_factors,
):

    calls = []

    monkeypatch.setattr(
        RetentionAPIClient,
        "get_prediction_batches",
        lambda self: batch_response,
    )

    monkeypatch.setattr(
        RetentionAPIClient,
        "get_batch_overview",
        lambda self, batch_id: batch_overview,
    )

    def get_high_risk_customers(
        self,
        batch_id,
        minimum_probability,
        limit,
    ):

        calls.append({
            "batch_id": batch_id,
            "minimum_probability": (
                minimum_probability
            ),
            "limit": limit,
        })

        return [
            record
            for record in risk_records
            if record["churn_probability"]
            >= minimum_probability
        ][:limit]

    monkeypatch.setattr(
        RetentionAPIClient,
        "get_high_risk_customers",
        get_high_risk_customers,
    )

    monkeypatch.setattr(
        RetentionAPIClient,
        "get_risk_factors",
        lambda self, batch_id: risk_factors,
    )

    return calls


def create_app():

    return AppTest.from_string(
        """
from dashboard.views.risk_analytics import render

render()
""",
        default_timeout=30,
    )


def get_metrics(app):

    return {
        metric.label: metric.value
        for metric in app.metric
    }


def test_risk_analytics_metrics(risk_backend):

    app = create_app().run()

    assert not app.exception

    metrics = get_metrics(app)

    assert metrics["Total predictions"] == "100"

    assert metrics["Predicted churners"] == "30"

    assert metrics["Predicted churn rate"] == "30.00%"

    assert metrics[
        "Average churn probability"
    ] == "32.00%"

    assert app.session_state[
        "selected_batch_id"
    ] == 2

    assert len(app.get("plotly_chart")) == 3


def test_risk_ranking(risk_backend):

    app = create_app().run()

    assert not app.exception

    ranking = app.dataframe[0].value

    assert ranking["risk_rank"].tolist() == [1, 2]

    assert ranking["customer_id"].tolist() == [
        "TEST-001",
        "TEST-002",
    ]

    assert ranking[
        "churn_probability"
    ].tolist() == pytest.approx([
        0.85,
        0.60,
    ])

    assert ranking[
        "monthly_charges"
    ].tolist() == pytest.approx([
        85.50,
        75.00,
    ])

    assert len(app.get("download_button")) == 1


def test_probability_filter(risk_backend):

    app = create_app().run()

    app.slider[0].set_value(0.80).run()

    assert not app.exception

    assert risk_backend[-1][
        "minimum_probability"
    ] == pytest.approx(0.80)

    ranking = app.dataframe[0].value

    assert len(ranking) == 1

    assert ranking.iloc[0][
        "customer_id"
    ] == "TEST-001"


def test_maximum_customers_filter(risk_backend):

    app = create_app().run()

    selector = next(
        item
        for item in app.selectbox
        if item.label == "Maximum customers"
    )

    selector.set_value(50).run()

    assert not app.exception

    assert risk_backend[-1]["limit"] == 50


def test_batch_selection(risk_backend):

    app = create_app().run()

    selector = next(
        item
        for item in app.selectbox
        if item.label == "Prediction batch"
    )

    selector.set_value(1).run()

    assert not app.exception

    assert app.session_state[
        "selected_batch_id"
    ] == 1

    assert risk_backend[-1]["batch_id"] == 1


def test_no_matching_high_risk_customers(
    risk_backend,
):

    app = create_app().run()

    app.slider[0].set_value(1.0).run()

    assert not app.exception

    assert any(
        "No customers match" in item.value
        for item in app.info
    )


def test_no_completed_batches(
    risk_backend,
    batch_response,
):

    batch_response.update({
        "total": 0,
        "batches": [],
    })

    app = create_app().run()

    assert not app.exception

    assert any(
        "No completed prediction batches"
        in item.value
        for item in app.info
    )

    assert not risk_backend


def test_limited_batch_listing(
    risk_backend,
    batch_response,
):

    batch_response["total"] = 150

    app = create_app().run()

    assert not app.exception

    assert any(
        "100 most recent" in item.value
        for item in app.caption
    )


def test_empty_batch_overview(
    risk_backend,
    batch_overview,
    risk_records,
    risk_factors,
):

    batch_overview.update({
        "total_predictions": 0,
        "predicted_churners": 0,
        "predicted_non_churners": 0,
        "average_churn_probability": None,
    })

    risk_records.clear()

    risk_factors.clear()

    app = create_app().run()

    assert not app.exception

    metrics = get_metrics(app)

    assert metrics["Predicted churn rate"] == "0.00%"

    assert metrics[
        "Average churn probability"
    ] == "0.00%"

    assert not app.get("plotly_chart")


def test_batch_without_explanations(
    risk_backend,
    risk_factors,
):

    risk_factors.clear()

    app = create_app().run()

    assert not app.exception

    assert any(
        "does not contain explanations"
        in item.value
        for item in app.info
    )


def test_risk_factors_sorted_by_importance(
    risk_backend,
):

    app = create_app().run()

    assert not app.exception

    factors = app.dataframe[1].value

    assert factors["feature_name"].tolist() == [
        "Contract",
        "tenure",
    ]

    assert factors[
        "mean_absolute_contribution"
    ].tolist() == pytest.approx([
        0.65,
        0.40,
    ])


def test_explanation_provenance_filter(
    risk_backend,
):

    app = create_app().run()

    selector = next(
        item
        for item in app.selectbox
        if item.label == (
            "Explanation method and version"
        )
    )

    selector.set_value(1).run()

    assert not app.exception

    factors = app.dataframe[1].value

    assert len(factors) == 1

    assert factors.iloc[0][
        "explanation_method"
    ] == "interventional"

    assert factors.iloc[0][
        "explanation_version"
    ] == "1.0.0"


def test_risk_analytics_backend_failure(
    monkeypatch,
):

    def failing_request(self):

        raise APIClientError(
            "Risk analytics unavailable."
        )

    monkeypatch.setattr(
        RetentionAPIClient,
        "get_prediction_batches",
        failing_request,
    )

    app = create_app().run()

    assert not app.exception

    assert any(
        "Risk analytics unavailable" in item.value
        for item in app.error
    )