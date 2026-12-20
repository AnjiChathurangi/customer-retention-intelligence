"""Validate embedded FastAPI lifecycle and requests."""

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, HTTPException

import pytest

from dashboard.embedded_api import EmbeddedAPI

from dashboard.api_client import (
    RetentionAPIClient,
    APIClientError,
)


def test_embedded_backend(monkeypatch):

    lifecycle = []

    @asynccontextmanager
    async def lifespan(app):

        lifecycle.append("started")

        app.state.ready = True

        yield

        lifecycle.append("stopped")

    application = FastAPI(lifespan=lifespan)

    @application.get("/api/v1/health")
    def health(request: Request):

        return {
            "status": "healthy",
            "ready": request.app.state.ready,
        }

    @application.post("/api/v1/predictions/stored")
    def blocked():

        raise HTTPException(
            status_code=403,
            detail="Database writes disabled.",
        )

    backend = EmbeddedAPI(application)

    try:

        monkeypatch.setenv(
            "RETENTION_EMBEDDED_API",
            "1",
        )

        monkeypatch.setattr(
            "dashboard.embedded_api.get_embedded_api",
            lambda: backend,
        )

        api = RetentionAPIClient()

        assert api.get_health() == {
            "status": "healthy",
            "ready": True,
        }

        assert lifecycle == ["started"]

        with pytest.raises(APIClientError) as exc:

            api.predict_stored_customer(
                snapshot_id=1
            )

        assert exc.value.status_code == 403

    finally:

        backend.close()

    assert lifecycle == [
        "started",
        "stopped",
    ]