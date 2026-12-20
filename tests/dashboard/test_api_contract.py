"""Dashboard and FastAPI contract integration tests."""

from threading import Lock

import httpx
import pytest

from fastapi.testclient import TestClient

from dashboard.api_client import (
    RetentionAPIClient,
    APIClientError,
)

from dashboard.components.customer_form import (
    DEFAULT_CUSTOMER,
)

from src.api.main import create_app

from src.prediction import ChurnPredictor

from src.explanation_service import ChurnExplainer


@pytest.fixture(scope="module")
def application():

    app = create_app()

    predictor = ChurnPredictor()

    app.state.predictor = predictor

    app.state.explainer = ChurnExplainer(
        predictor=predictor,
        explanation_method="tree_path_dependent",
    )

    app.state.inference_lock = Lock()

    return app


@pytest.fixture
def api(application, monkeypatch):

    test_client = TestClient(application)

    original_client = httpx.Client

    def handler(request):

        response = test_client.request(
            method=request.method,
            url=str(request.url),
            content=request.content,
            headers=dict(request.headers),
        )

        return httpx.Response(
            status_code=response.status_code,
            content=response.content,
            headers={
                "content-type": response.headers.get(
                    "content-type",
                    "application/json",
                ),
            },
        )

    def client_factory(*args, **kwargs):

        return original_client(
            *args,
            transport=httpx.MockTransport(handler),
            **kwargs,
        )

    monkeypatch.setattr(
        "dashboard.api_client.httpx.Client",
        client_factory,
    )

    try:

        yield RetentionAPIClient(
            base_url="http://testserver/api/v1"
        )

    finally:

        test_client.close()


def test_dashboard_prediction_contract(api):

    result = api.predict_customer(
        DEFAULT_CUSTOMER
    )

    assert result["churn_probability"] == (
        pytest.approx(0.603224, abs=1e-6)
    )

    assert result["predicted_churn"] == 1

    assert result["model_version"] == "1.0.0"


def test_dashboard_batch_contract(api):

    result = api.predict_batch(
        [
            DEFAULT_CUSTOMER,
            DEFAULT_CUSTOMER,
        ]
    )

    assert result["total_customers"] == 2

    assert len(result["predictions"]) == 2


def test_dashboard_explanation_contract(api):

    prediction = api.predict_customer(
        DEFAULT_CUSTOMER
    )

    explanation = api.explain_customer(
        DEFAULT_CUSTOMER,
        top_n=5,
    )

    assert explanation["churn_probability"] == (
        pytest.approx(
            prediction["churn_probability"],
            abs=1e-12,
            rel=0,
        )
    )

    assert explanation["explanation_version"] == (
        "1.1.0"
    )

    assert len(
        explanation["all_feature_contributions"]
    ) == 26


def test_dashboard_invalid_input_contract(api):

    customer = {
        **DEFAULT_CUSTOMER,
        "tenure": -1,
    }

    with pytest.raises(APIClientError) as exc:

        api.predict_customer(customer)

    assert exc.value.status_code == 422


def test_dashboard_model_information_contract(api):

    result = api.get_model_info()

    assert result["model_version"] == "1.0.0"

    assert result["classification_threshold"] == 0.35

    assert result["raw_feature_count"] == 19