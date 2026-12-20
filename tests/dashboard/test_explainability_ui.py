"""Automated tests for individual customer explanations."""

import pytest

from streamlit.testing.v1 import AppTest

from dashboard.api_client import (
    RetentionAPIClient,
    APIClientError,
)

from dashboard.components.customer_form import (
    DEFAULT_CUSTOMER,
)


@pytest.fixture
def explanation_response():

    return {
        "churn_probability": 0.603224,
        "predicted_churn": 1,
        "prediction_label": "Churn",
        "classification_threshold": 0.35,
        "model_version": "1.0.0",
        "explanation_method": "tree_path_dependent",
        "explanation_version": "1.1.0",
        "contribution_unit": "calibrated_log_odds",
        "reference_log_odds": -1.2,
        "reference_probability_from_log_odds": 0.2315,
        "calibrated_log_odds": 0.4189,
        "reconstruction_error": 0.0,
        "all_feature_contributions": {
            "tenure": 1.2,
            "Contract": 0.6,
            "OnlineSecurity": -0.1811,
        },
        "risk_increasing_factors": [
            {
                "feature": "tenure",
                "display_name": "Customer tenure",
                "feature_value": "12 months",
                "contribution": 1.2,
                "suggested_action": (
                    "Review customer engagement."
                ),
            },
            {
                "feature": "Contract",
                "display_name": "Contract type",
                "feature_value": "Month-to-month",
                "contribution": 0.6,
                "suggested_action": None,
            },
        ],
        "risk_decreasing_factors": [
            {
                "feature": "OnlineSecurity",
                "display_name": "Online security",
                "feature_value": "Yes",
                "contribution": -0.1811,
                "suggested_action": None,
            },
        ],
    }


@pytest.fixture
def explanation_backend(
    monkeypatch,
    explanation_response,
):

    calls = []

    def explain_customer(self, customer, top_n=5):

        calls.append({
            "customer": customer.copy(),
            "top_n": top_n,
        })

        return explanation_response

    monkeypatch.setattr(
        RetentionAPIClient,
        "explain_customer",
        explain_customer,
    )

    return calls


def create_app():

    return AppTest.from_string(
        """
from dashboard.views.explainability import render

render()
""",
        default_timeout=30,
    )


def submit_explanation(app):

    button = next(
        item
        for item in app.button
        if item.label == "Generate explanation"
    )

    return button.click().run()


def get_metrics(app):

    return {
        metric.label: metric.value
        for metric in app.metric
    }


def test_latest_prediction_explanation(
    explanation_backend,
):

    app = create_app()

    app.session_state["latest_prediction"] = {
        "features": DEFAULT_CUSTOMER.copy(),
    }

    app.run()

    assert not app.exception

    submit_explanation(app)

    assert not app.exception

    metrics = get_metrics(app)

    assert metrics["Churn probability"] == "60.32%"

    assert metrics["Predicted class"] == "Churn"

    assert metrics["Reference probability"] == "23.15%"

    assert explanation_backend[0]["customer"] == (
        DEFAULT_CUSTOMER
    )

    assert explanation_backend[0]["top_n"] == 5

    assert len(app.get("plotly_chart")) == 2

    assert len(app.get("download_button")) == 1

    assert any(
        "Suggested action" in item.value
        for item in app.caption
    )

    assert any(
        "not causation" in item.value
        for item in app.warning
    )


def test_selected_customer_explanation(
    explanation_backend,
):

    app = create_app()

    app.session_state[
        "selected_customer_features"
    ] = DEFAULT_CUSTOMER.copy()

    app.run()

    app.radio[0].set_value(
        "Selected customer"
    ).run()

    submit_explanation(app)

    assert not app.exception

    assert explanation_backend[0]["customer"] == (
        DEFAULT_CUSTOMER
    )

    assert app.session_state[
        "latest_explanation"
    ]["mode"] == "Selected customer"


def test_manual_customer_explanation(
    explanation_backend,
):

    app = create_app().run()

    app.radio[0].set_value(
        "Manual input"
    ).run()

    submit_explanation(app)

    assert not app.exception

    assert explanation_backend[0]["customer"] == (
        DEFAULT_CUSTOMER
    )

    assert app.session_state[
        "latest_explanation"
    ]["mode"] == "Manual input"


def test_custom_number_of_factors(
    explanation_backend,
):

    app = create_app()

    app.session_state["latest_prediction"] = {
        "features": DEFAULT_CUSTOMER.copy(),
    }

    app.run()

    app.slider[0].set_value(8)

    submit_explanation(app)

    assert not app.exception

    assert explanation_backend[-1]["top_n"] == 8


def test_explanation_persists_on_rerun(
    explanation_backend,
):

    app = create_app()

    app.session_state["latest_prediction"] = {
        "features": DEFAULT_CUSTOMER.copy(),
    }

    app.run()

    submit_explanation(app)

    app.run()

    assert not app.exception

    assert len(explanation_backend) == 1

    assert get_metrics(app)[
        "Churn probability"
    ] == "60.32%"


def test_explanation_hidden_after_source_change(
    explanation_backend,
):

    app = create_app()

    app.session_state["latest_prediction"] = {
        "features": DEFAULT_CUSTOMER.copy(),
    }

    app.run()

    submit_explanation(app)

    app.radio[0].set_value(
        "Selected customer"
    ).run()

    assert not app.exception

    assert not app.get("plotly_chart")


def test_explanation_hidden_after_customer_change(
    explanation_backend,
):

    app = create_app()

    app.session_state["latest_prediction"] = {
        "features": DEFAULT_CUSTOMER.copy(),
    }

    app.run()

    submit_explanation(app)

    customer = DEFAULT_CUSTOMER.copy()

    customer["tenure"] = 24

    app.session_state["latest_prediction"] = {
        "features": customer,
    }

    app.run()

    assert not app.exception

    assert not app.get("plotly_chart")


def test_empty_risk_factor_categories(
    explanation_backend,
    explanation_response,
):

    explanation_response[
        "risk_increasing_factors"
    ] = []

    explanation_response[
        "risk_decreasing_factors"
    ] = []

    app = create_app()

    app.session_state["latest_prediction"] = {
        "features": DEFAULT_CUSTOMER.copy(),
    }

    app.run()

    submit_explanation(app)

    assert not app.exception

    messages = [
        item.value
        for item in app.info
    ]

    assert messages.count(
        "No factors in this category."
    ) == 2


def test_invalid_customer_rejected(
    explanation_backend,
):

    customer = DEFAULT_CUSTOMER.copy()

    customer["TotalCharges"] = None

    app = create_app()

    app.session_state["latest_prediction"] = {
        "features": customer,
    }

    app.run()

    submit_explanation(app)

    assert not app.exception

    assert app.error

    assert not explanation_backend

    assert not app.get("plotly_chart")


def test_explanation_backend_failure(
    monkeypatch,
):

    def failing_request(self, customer, top_n):

        raise APIClientError(
            "Explanation service unavailable."
        )

    monkeypatch.setattr(
        RetentionAPIClient,
        "explain_customer",
        failing_request,
    )

    app = create_app()

    app.session_state["latest_prediction"] = {
        "features": DEFAULT_CUSTOMER.copy(),
    }

    app.run()

    submit_explanation(app)

    assert not app.exception

    assert any(
        "Explanation service unavailable"
        in item.value
        for item in app.error
    )

    assert "latest_explanation" not in (
        app.session_state
    )