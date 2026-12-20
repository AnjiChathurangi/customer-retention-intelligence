"""Automated system and inference API tests."""

from threading import Lock
from unittest.mock import Mock, MagicMock

import pytest

from fastapi.testclient import TestClient

from sqlalchemy.exc import OperationalError

from src.api.main import create_app
from src.prediction import ChurnPredictor
from src.explanation_service import ChurnExplainer

from src.api.dependencies import (
    get_db_session,
)


PREFIX = "/api/v1"


CUSTOMER = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 12,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 85.5,
    "TotalCharges": 1026.0,
}


@pytest.fixture(scope="module")
def predictor():

    return ChurnPredictor()


@pytest.fixture(scope="module")
def explainer(predictor):

    return ChurnExplainer(
        predictor=predictor,
        explanation_method="tree_path_dependent",
    )


@pytest.fixture
def application(predictor, explainer):

    app = create_app()

    app.state.predictor = predictor
    app.state.explainer = explainer
    app.state.inference_lock = Lock()

    engine = MagicMock()

    engine.connect.return_value \
        .__enter__.return_value \
        .execute.return_value \
        .scalar_one.return_value = 1

    app.state.engine = engine

    session = Mock()

    session.get.return_value = None

    app.dependency_overrides[get_db_session] = (
        lambda: session
    )

    return app


@pytest.fixture
def client(application):

    # Do not enter TestClient as a context manager.
    # This intentionally bypasses the real lifespan.

    client = TestClient(
        application,
        raise_server_exceptions=False,
    )

    try:
        yield client

    finally:
        client.close()


def test_root(client):

    response = client.get("/")

    assert response.status_code == 200


def test_health(client):

    response = client.get(f"{PREFIX}/health")

    assert response.status_code == 200

    assert response.json()["status"] == "healthy"


def test_readiness(client):

    response = client.get(f"{PREFIX}/ready")

    assert response.status_code == 200

    assert response.json()["database"] == "connected"


def test_database_unavailable(client, application):

    application.state.engine.connect.side_effect = (
        OperationalError(
            "SELECT 1",
            {},
            Exception("Connection unavailable"),
        )
    )

    response = client.get(f"{PREFIX}/ready")

    assert response.status_code == 503


def test_model_information(client):

    response = client.get(f"{PREFIX}/model/info")

    assert response.status_code == 200

    result = response.json()

    assert result["model_version"] == "1.0.0"

    assert result["classification_threshold"] == 0.35

    assert result["raw_feature_count"] == 19

    assert result["explanation_version"] == "1.1.0"


def test_openapi_documentation(client):

    response = client.get("/openapi.json")

    assert response.status_code == 200

    paths = response.json()["paths"]

    assert f"{PREFIX}/predictions/single" in paths

    assert f"{PREFIX}/retention/campaigns" in paths


def test_single_prediction(client, predictor):

    response = client.post(
        f"{PREFIX}/predictions/single",
        json=CUSTOMER,
    )

    assert response.status_code == 200

    expected = predictor.predict_customer(CUSTOMER)

    result = response.json()

    assert result["churn_probability"] == pytest.approx(
        expected["churn_probability"],
        abs=1e-12,
        rel=0,
    )

    assert result["predicted_churn"] == 1


def test_batch_prediction(client):

    response = client.post(
        f"{PREFIX}/predictions/batch",
        json={"customers": [CUSTOMER, CUSTOMER]},
    )

    assert response.status_code == 200

    result = response.json()

    assert result["total_customers"] == 2

    assert result["predicted_churners"] == 2

    assert len(result["predictions"]) == 2


def test_single_explanation(client):

    response = client.post(
        f"{PREFIX}/explanations/single",
        json={
            "customer": CUSTOMER,
            "top_n": 5,
        },
    )

    assert response.status_code == 200

    result = response.json()

    assert result["explanation_method"] == (
        "tree_path_dependent"
    )

    assert result["explanation_version"] == "1.1.0"

    assert len(result["all_feature_contributions"]) == 26

    assert abs(result["reconstruction_error"]) < 1e-7


def test_prediction_explanation_parity(client):

    prediction = client.post(
        f"{PREFIX}/predictions/single",
        json=CUSTOMER,
    )

    explanation = client.post(
        f"{PREFIX}/explanations/single",
        json={"customer": CUSTOMER},
    )

    assert prediction.status_code == 200

    assert explanation.status_code == 200

    assert (
        prediction.json()["churn_probability"]
        == pytest.approx(
            explanation.json()["churn_probability"],
            abs=1e-12,
            rel=0,
        )
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("tenure", -1),
        ("tenure", 1.5),
        ("SeniorCitizen", 2),
        ("MonthlyCharges", -10),
        ("TotalCharges", None),
        ("Contract", ""),
        ("Churn", "Yes"),
    ],
)
def test_invalid_prediction(client, field, value):

    payload = {**CUSTOMER, field: value}

    response = client.post(
        f"{PREFIX}/predictions/single",
        json=payload,
    )

    assert response.status_code == 422


def test_empty_batch(client):

    response = client.post(
        f"{PREFIX}/predictions/batch",
        json={"customers": []},
    )

    assert response.status_code == 422


def test_invalid_explanation_top_n(client):

    response = client.post(
        f"{PREFIX}/explanations/single",
        json={
            "customer": CUSTOMER,
            "top_n": 27,
        },
    )

    assert response.status_code == 422


@pytest.mark.parametrize(
    "path",
    [
        "/customers/999999999",
        "/predictions/999999999",
        "/predictions/999999999/explanations",
        "/analytics/batches/999999999",
        "/retention/campaigns/999999999",
    ],
)
def test_missing_records(client, path):

    response = client.get(f"{PREFIX}{path}")

    assert response.status_code == 404


@pytest.mark.parametrize(
    "path",
    [
        "/customers/0",
        "/customers?limit=101",
        "/customers?offset=-1",
        "/predictions/0",
        "/analytics/high-risk?batch_id=0",
    ],
)
def test_invalid_query_parameters(client, path):

    response = client.get(f"{PREFIX}{path}")

    assert response.status_code == 422


def test_unexpected_error_is_sanitized(
    client,
    application,
    monkeypatch,
):

    def failing_prediction(customer):

        raise RuntimeError(
            "Sensitive internal implementation details"
        )

    monkeypatch.setattr(
        application.state.predictor,
        "predict_customer",
        failing_prediction,
    )

    response = client.post(
        f"{PREFIX}/predictions/single",
        json=CUSTOMER,
    )

    assert response.status_code == 500

    assert response.json() == {
        "detail": "Internal server error."
    }

    assert "Sensitive" not in response.text