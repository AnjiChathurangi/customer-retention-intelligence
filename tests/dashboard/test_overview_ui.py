"""Automated tests for the executive overview page."""

import pytest

from streamlit.testing.v1 import AppTest

from dashboard.api_client import (
    RetentionAPIClient,
    APIClientError,
)

from dashboard.views.overview import load_overview


@pytest.fixture(autouse=True)
def clear_overview_cache():

    load_overview.clear()

    yield

    load_overview.clear()


@pytest.fixture
def overview_response():

    return {
        "total_customers": 100,
        "observed_churners": 25,
        "observed_non_churners": 75,
        "average_monthly_charges": 65.50,
        "average_tenure": 32.4,
    }


@pytest.fixture
def model_response():

    return {
        "model_version": "1.0.0",
        "classification_threshold": 0.35,
        "raw_feature_count": 19,
        "explanation_version": "1.1.0",
    }


@pytest.fixture
def overview_backend(
    monkeypatch,
    overview_response,
    model_response,
):

    calls = []

    def get_overview(self):

        calls.append("overview")

        return overview_response

    monkeypatch.setattr(
        RetentionAPIClient,
        "get_customer_overview",
        get_overview,
    )

    monkeypatch.setattr(
        RetentionAPIClient,
        "get_model_info",
        lambda self: model_response,
    )

    return calls


def create_app():

    return AppTest.from_string(
        """
from dashboard.views.overview import render

render()
""",
        default_timeout=30,
    )


def get_metrics(app):

    return {
        metric.label: metric.value
        for metric in app.metric
    }


def test_overview_metrics(overview_backend):

    app = create_app().run()

    assert not app.exception

    metrics = get_metrics(app)

    assert metrics["Total customers"] == "100"

    assert metrics["Historical churn rate"] == "25.00%"

    assert metrics["Average monthly charges"] == "$65.50"

    assert metrics["Average tenure"] == "32.4 months"

    assert metrics["Churned customers"] == "25"

    assert metrics["Non-churned customers"] == "75"

    assert metrics["Model version"] == "1.0.0"

    assert metrics["Classification threshold"] == "35%"

    assert str(metrics["Raw features"]) == "19"

    assert metrics["Explanation version"] == "1.1.0"

    assert len(app.get("plotly_chart")) == 1


def test_overview_without_historical_outcomes(
    overview_backend,
    overview_response,
):

    overview_response.update({
        "total_customers": 0,
        "observed_churners": 0,
        "observed_non_churners": 0,
        "average_monthly_charges": None,
        "average_tenure": None,
    })

    app = create_app().run()

    assert not app.exception

    metrics = get_metrics(app)

    assert metrics["Historical churn rate"] == "0.00%"

    assert metrics["Average monthly charges"] == "$0.00"

    assert metrics["Average tenure"] == "0.0 months"

    assert any(
        "No historical outcomes" in item.value
        for item in app.info
    )

    assert not app.get("plotly_chart")


def test_overview_backend_failure(monkeypatch):

    def failing_request(self):

        raise APIClientError("Overview unavailable.")

    monkeypatch.setattr(
        RetentionAPIClient,
        "get_customer_overview",
        failing_request,
    )

    app = create_app().run()

    assert not app.exception

    assert any(
        "Overview unavailable" in item.value
        for item in app.error
    )


def test_overview_cache_and_refresh(
    overview_backend,
    overview_response,
):

    app = create_app().run()

    assert not app.exception

    assert len(overview_backend) == 1

    overview_response["total_customers"] = 200

    app.run()

    assert not app.exception

    assert len(overview_backend) == 1

    assert get_metrics(app)["Total customers"] == "100"

    refresh = next(
        button
        for button in app.button
        if button.label == "Refresh overview"
    )

    refresh.click().run()

    assert not app.exception

    assert len(overview_backend) == 2

    assert get_metrics(app)["Total customers"] == "200"