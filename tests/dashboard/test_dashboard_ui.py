"""Automated Streamlit page interaction tests."""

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
def prediction_result():

    return {
        "churn_probability": 0.603224,
        "predicted_churn": 1,
        "prediction_label": "Churn",
        "classification_threshold": 0.35,
        "model_version": "1.0.0",
    }


def test_manual_prediction_page(
    monkeypatch,
    prediction_result,
):

    def mock_prediction(self, customer):

        assert customer == DEFAULT_CUSTOMER

        return prediction_result

    monkeypatch.setattr(
        RetentionAPIClient,
        "predict_customer",
        mock_prediction,
    )

    app = AppTest.from_string(
        """
from dashboard.views.prediction import render

render()
"""
    )

    app.run()

    assert not app.exception

    submit_button = next(
        button
        for button in app.button
        if button.label == "Predict churn"
    )

    submit_button.click().run()

    assert not app.exception

    metrics = {
        metric.label: metric.value
        for metric in app.metric
    }

    assert metrics["Churn probability"] == "60.32%"

    assert metrics["Model version"] == "1.0.0"


def test_prediction_backend_failure(monkeypatch):

    def failing_prediction(self, customer):

        raise APIClientError(
            "Backend unavailable."
        )

    monkeypatch.setattr(
        RetentionAPIClient,
        "predict_customer",
        failing_prediction,
    )

    app = AppTest.from_string(
        """
from dashboard.views.prediction import render

render()
"""
    )

    app.run()

    submit_button = next(
        button
        for button in app.button
        if button.label == "Predict churn"
    )

    submit_button.click().run()

    assert not app.exception

    assert any(
        "Backend unavailable" in error.value
        for error in app.error
    )


def test_existing_customer_requires_selection():

    app = AppTest.from_string(
        """
from dashboard.views.prediction import render

render()
""",
        default_timeout=30,
    )

    app.run()

    app.radio[0].set_value(
        "Existing customer"
    ).run()

    assert not app.exception

    assert any(
        "Customer Explorer" in message.value
        for message in app.info
    )


def test_explanation_requires_customer():

    app = AppTest.from_string(
        """
from dashboard.views.explainability import render

render()
"""
    )

    app.run()

    assert not app.exception

    submit_button = next(
        button
        for button in app.button
        if button.label == "Generate explanation"
    )

    assert submit_button.disabled


def test_empty_campaign_list(monkeypatch):

    monkeypatch.setattr(
        RetentionAPIClient,
        "get_campaigns",
        lambda self, **kwargs: [],
    )

    app = AppTest.from_string(
        """
from dashboard.views.retention import render

render()
"""
    )

    app.run()

    assert not app.exception

    assert any(
        "No campaigns" in message.value
        for message in app.info
    )