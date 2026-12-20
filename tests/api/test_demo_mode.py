"""Validate public demonstration restrictions."""

from unittest.mock import Mock

import pytest

from fastapi.testclient import TestClient

from src.api.main import create_app


@pytest.mark.parametrize(
    "endpoint",
    [
        "/predictions/stored",
        "/retention/campaigns",
    ],
)
def test_demo_database_write_blocked(
    monkeypatch,
    endpoint,
):

    monkeypatch.setenv(
        "RETENTION_DEMO_MODE",
        "1",
    )

    client = TestClient(create_app())

    try:
        response = client.post(
            f"/api/v1{endpoint}",
            json={},
        )

        assert response.status_code == 403

    finally:
        client.close()


def test_demo_health_available(monkeypatch):

    monkeypatch.setenv(
        "RETENTION_DEMO_MODE",
        "1",
    )

    client = TestClient(create_app())

    try:
        response = client.get("/api/v1/health")

        assert response.status_code == 200

    finally:
        client.close()


@pytest.mark.parametrize(
    "endpoint",
    [
        "/predictions/single",
        "/predictions/batch",
        "/explanations/single",
    ],
)
def test_demo_stateless_requests_allowed(
    monkeypatch,
    endpoint,
):

    monkeypatch.setenv(
        "RETENTION_DEMO_MODE",
        "1",
    )

    app = create_app()

    app.state.predictor = Mock()
    app.state.explainer = Mock()

    client = TestClient(app)

    try:

        response = client.post(
            f"/api/v1{endpoint}",
            json={},
        )

        # Invalid input should reach normal API validation.
        assert response.status_code == 422

    finally:
        client.close()


def test_local_mode_not_restricted(monkeypatch):

    monkeypatch.delenv(
        "RETENTION_DEMO_MODE",
        raising=False,
    )

    client = TestClient(create_app())

    try:

        response = client.post(
            "/api/v1/unknown",
            json={},
        )

        assert response.status_code == 404

    finally:
        client.close()