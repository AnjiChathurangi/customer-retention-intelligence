"""Tests for dashboard HTTP communication."""

import json

import httpx
import pytest

from dashboard.api_client import (
    RetentionAPIClient,
    APIClientError,
)


@pytest.fixture
def mock_transport(monkeypatch):

    original_client = httpx.Client

    def configure(handler):

        transport = httpx.MockTransport(handler)

        def client_factory(*args, **kwargs):

            return original_client(
                *args,
                transport=transport,
                **kwargs,
            )

        monkeypatch.setattr(
            "dashboard.api_client.httpx.Client",
            client_factory,
        )

    return configure


@pytest.fixture
def api():

    return RetentionAPIClient(
        base_url="http://testserver/api/v1",
        timeout=5,
    )


def test_base_url_normalization():

    api = RetentionAPIClient(
        base_url="http://testserver/api/v1/"
    )

    assert api.base_url == (
        "http://testserver/api/v1"
    )


def test_successful_get(api, mock_transport):

    def handler(request):

        assert request.method == "GET"

        assert request.url.path == "/api/v1/health"

        return httpx.Response(
            200,
            json={"status": "healthy"},
        )

    mock_transport(handler)

    assert api.get_health() == {
        "status": "healthy"
    }


def test_query_parameters(api, mock_transport):

    def handler(request):

        assert request.url.params["offset"] == "20"

        assert request.url.params["limit"] == "10"

        return httpx.Response(
            200,
            json={"customers": []},
        )

    mock_transport(handler)

    result = api.get_customers(
        offset=20,
        limit=10,
    )

    assert result == {"customers": []}


def test_prediction_batch_listing(api, mock_transport):

    def handler(request):

        assert request.url.path == (
            "/api/v1/analytics/batches"
        )

        return httpx.Response(
            200,
            json={
                "total": 0,
                "batches": [],
            },
        )

    mock_transport(handler)

    assert api.get_prediction_batches()["total"] == 0


def test_post_payload(api, mock_transport):

    def handler(request):

        assert request.method == "POST"

        assert request.url.path == (
            "/api/v1/predictions/stored"
        )

        payload = json.loads(request.content)

        assert payload == {
            "snapshot_id": 123,
            "include_explanations": True,
        }

        return httpx.Response(
            201,
            json={"prediction_id": 456},
        )

    mock_transport(handler)

    result = api.predict_stored_customer(123)

    assert result["prediction_id"] == 456


@pytest.mark.parametrize(
    "status_code",
    [400, 404, 409, 500, 503],
)
def test_http_errors(
    api,
    mock_transport,
    status_code,
):

    mock_transport(
        lambda request: httpx.Response(
            status_code,
            json={"detail": "Request failed."},
        )
    )

    with pytest.raises(APIClientError) as exc:

        api.get_health()

    assert exc.value.status_code == status_code

    assert str(exc.value) == "Request failed."


def test_validation_error(api, mock_transport):

    mock_transport(
        lambda request: httpx.Response(
            422,
            json={
                "detail": [
                    {"msg": "Invalid input"}
                ]
            },
        )
    )

    with pytest.raises(
        APIClientError,
        match="Request validation failed",
    ):

        api.get_health()


def test_timeout(api, mock_transport):

    def handler(request):

        raise httpx.ReadTimeout(
            "Timeout",
            request=request,
        )

    mock_transport(handler)

    with pytest.raises(
        APIClientError,
        match="timed out",
    ):

        api.get_health()


def test_connection_error(api, mock_transport):

    def handler(request):

        raise httpx.ConnectError(
            "Connection failed",
            request=request,
        )

    mock_transport(handler)

    with pytest.raises(
        APIClientError,
        match="Unable to connect",
    ):

        api.get_health()


def test_invalid_json_response(api, mock_transport):

    mock_transport(
        lambda request: httpx.Response(
            200,
            text="Invalid JSON",
        )
    )

    with pytest.raises(
        APIClientError,
        match="invalid response",
    ):

        api.get_health()


def test_non_json_error_response(api, mock_transport):

    mock_transport(
        lambda request: httpx.Response(
            502,
            text="Bad gateway",
        )
    )

    with pytest.raises(APIClientError) as exc:

        api.get_health()

    assert exc.value.status_code == 502

@pytest.mark.parametrize(
    "payload",
    [
        [],
        ["Unexpected error"],
        "Unexpected error",
        123,
        None,
    ],
)
def test_non_dictionary_error_payload(
    api,
    mock_transport,
    payload,
):

    mock_transport(
        lambda request: httpx.Response(
            500,
            json=payload,
        )
    )

    with pytest.raises(APIClientError) as exc:

        api.get_health()

    assert exc.value.status_code == 500

    assert str(exc.value) == "API request failed."


