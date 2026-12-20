"""Automated tests for dashboard layout and system status."""

import pytest

from streamlit.testing.v1 import AppTest

from dashboard.api_client import (
    RetentionAPIClient,
    APIClientError,
)

from dashboard.components.layout import (
    load_system_status,
)


@pytest.fixture(autouse=True)
def clear_status_cache():

    load_system_status.clear()

    yield

    load_system_status.clear()


@pytest.fixture
def readiness_response():

    return {
        "status": "ready",
    }


@pytest.fixture
def model_response():

    return {
        "model_version": "1.0.0",
        "classification_threshold": 0.35,
        "explanation_version": "1.1.0",
    }


@pytest.fixture
def status_backend(
    monkeypatch,
    readiness_response,
    model_response,
):

    calls = []

    def get_readiness(self):

        calls.append("readiness")

        return readiness_response

    monkeypatch.setattr(
        RetentionAPIClient,
        "get_readiness",
        get_readiness,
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
from dashboard.components.layout import render_sidebar

render_sidebar()
""",
        default_timeout=30,
    )


def test_sidebar_backend_ready(
    status_backend,
):

    app = create_app().run()

    assert not app.exception

    assert any(
        item.value == "Backend connected"
        for item in app.success
    )

    captions = [
        item.value
        for item in app.caption
    ]

    assert "Model version: 1.0.0" in captions

    assert (
        "Classification threshold: 35%"
        in captions
    )

    assert "Explanation version: 1.1.0" in captions


def test_sidebar_backend_not_ready(
    status_backend,
    readiness_response,
):

    readiness_response["status"] = "not_ready"

    app = create_app().run()

    assert not app.exception

    assert any(
        "Backend not ready" in item.value
        for item in app.warning
    )


def test_sidebar_backend_unavailable(
    monkeypatch,
):

    def failing_request(self):

        raise APIClientError(
            "Connection refused."
        )

    monkeypatch.setattr(
        RetentionAPIClient,
        "get_readiness",
        failing_request,
    )

    app = create_app().run()

    assert not app.exception

    assert any(
        "Backend unavailable" in item.value
        for item in app.error
    )

    assert any(
        "Connection refused" in item.value
        for item in app.caption
    )


def test_sidebar_refresh_status(
    status_backend,
    readiness_response,
):

    app = create_app().run()

    assert not app.exception

    assert len(status_backend) == 1

    readiness_response["status"] = "not_ready"

    app.run()

    assert not app.exception

    assert len(status_backend) == 1

    assert app.success

    refresh = next(
        item
        for item in app.button
        if item.label == "Refresh system status"
    )

    refresh.click().run()

    assert not app.exception

    assert len(status_backend) == 2

    assert any(
        "Backend not ready" in item.value
        for item in app.warning
    )


def test_page_header():

    app = AppTest.from_string(
        """
from dashboard.components.layout import page_header

page_header(
    "Test dashboard",
    "Test description",
)
""",
        default_timeout=30,
    ).run()

    assert not app.exception

    assert app.title[0].value == "Test dashboard"

    assert app.caption[0].value == "Test description"