"""PostgreSQL-backed REST API integration tests."""

from threading import Lock
from uuid import uuid4

import pytest

from fastapi.testclient import TestClient

from sqlalchemy import select, func
from sqlalchemy.orm import sessionmaker

from src.api.main import create_app

from src.api.dependencies import get_db_session

from src.prediction import ChurnPredictor

from src.database.prediction_service import (
    DatabasePredictionService,
)

from src.database.retention_service import (
    RetentionService,
)

from src.database.models import (
    ChurnPrediction,
    PredictionExplanation,
    RetentionCampaign,
    RetentionAction,
    RetentionOutcome,
)


pytestmark = pytest.mark.integration

PREFIX = "/api/v1"


@pytest.fixture(scope="module")
def predictor():

    return ChurnPredictor()


@pytest.fixture
def api_context(
    db_session,
    snapshot_factory,
    predictor,
):

    snapshot = snapshot_factory(
        observed_churn=True
    )

    snapshot_id = snapshot.id
    customer_id = snapshot.customer_id

    # Release the fixture's savepoint while retaining
    # the outer test transaction.

    db_session.commit()

    connection = db_session.get_bind()

    factory = sessionmaker(
        bind=connection,
        autoflush=False,
        expire_on_commit=False,
        join_transaction_mode="create_savepoint",
    )

    prediction_service = DatabasePredictionService(
        session_factory=factory,
        predictor=predictor,
    )

    app = create_app()

    app.state.predictor = predictor

    app.state.explainer = (
        prediction_service.explainer
    )

    app.state.database_prediction_service = (
        prediction_service
    )

    app.state.retention_service = (
        RetentionService(factory)
    )

    app.state.inference_lock = Lock()

    def override_session():

        with factory() as session:

            try:

                yield session

                session.commit()

            except BaseException:

                session.rollback()

                raise

    app.dependency_overrides[get_db_session] = (
        override_session
    )

    client = TestClient(app)

    try:

        yield {
            "client": client,
            "factory": factory,
            "snapshot_id": snapshot_id,
            "customer_id": customer_id,
        }

    finally:

        client.close()

        app.dependency_overrides.clear()


def create_prediction(context, explanations=True):

    response = context["client"].post(
        f"{PREFIX}/predictions/stored",
        json={
            "snapshot_id": context["snapshot_id"],
            "include_explanations": explanations,
        },
    )

    assert response.status_code == 201

    return response.json()


def create_campaign(context, batch_id):

    response = context["client"].post(
        f"{PREFIX}/retention/campaigns",
        json={
            "batch_id": batch_id,
            "campaign_name": f"API-TEST-{uuid4().hex}",
            "capacity": 1.0,
        },
    )

    assert response.status_code == 201

    return response.json()


def test_customer_retrieval(api_context):

    response = api_context["client"].get(
        f"{PREFIX}/customers/"
        f"{api_context['customer_id']}"
    )

    assert response.status_code == 200

    result = response.json()

    assert result["latest_snapshot"]["id"] == (
        api_context["snapshot_id"]
    )

    assert "observed_churn" not in (
        result["latest_snapshot"]
    )


def test_customer_history(api_context):

    response = api_context["client"].get(
        f"{PREFIX}/customers/"
        f"{api_context['customer_id']}/snapshots"
    )

    assert response.status_code == 200

    assert len(response.json()) == 1


def test_stored_prediction_with_explanations(api_context):

    result = create_prediction(api_context)

    assert result["explanations_inserted"] == 26

    with api_context["factory"]() as session:

        prediction = session.get(
            ChurnPrediction,
            result["prediction_id"],
        )

        assert prediction is not None

        assert prediction.model_version == "1.0.0"

        assert prediction.explanation_version == "1.1.0"

        assert prediction.snapshot_id == (
            api_context["snapshot_id"]
        )

        count = session.scalar(
            select(func.count())
            .select_from(PredictionExplanation)
            .where(
                PredictionExplanation.prediction_id
                == prediction.id
            )
        )

        assert count == 26


def test_stored_prediction_without_explanations(api_context):

    result = create_prediction(
        api_context,
        explanations=False,
    )

    assert result["explanations_inserted"] == 0

    with api_context["factory"]() as session:

        prediction = session.get(
            ChurnPrediction,
            result["prediction_id"],
        )

        assert prediction.explanation_method is None

        assert prediction.explanation_version is None


def test_retrieve_stored_prediction(api_context):

    result = create_prediction(api_context)

    response = api_context["client"].get(
        f"{PREFIX}/predictions/"
        f"{result['prediction_id']}"
    )

    assert response.status_code == 200

    assert response.json()["id"] == (
        result["prediction_id"]
    )


def test_retrieve_stored_explanations(api_context):

    result = create_prediction(api_context)

    response = api_context["client"].get(
        f"{PREFIX}/predictions/"
        f"{result['prediction_id']}/explanations"
    )

    assert response.status_code == 200

    assert len(response.json()) == 26


def test_missing_snapshot(api_context):

    response = api_context["client"].post(
        f"{PREFIX}/predictions/stored",
        json={"snapshot_id": 999999999},
    )

    assert response.status_code == 404


def test_campaign_creation(api_context):

    prediction = create_prediction(api_context)

    result = create_campaign(
        api_context,
        prediction["batch_id"],
    )

    assert result["status"] == "draft"

    assert result["selected_customers"] == 1

    with api_context["factory"]() as session:

        campaign = session.get(
            RetentionCampaign,
            result["campaign_id"],
        )

        assert campaign is not None

        actions = session.scalars(
            select(RetentionAction).where(
                RetentionAction.campaign_id
                == campaign.id
            )
        ).all()

        assert len(actions) == 1

        assert actions[0].status == "planned"

        assert actions[0].priority_rank == 1

        assert actions[0].prediction_id == (
            prediction["prediction_id"]
        )

        outcome_count = session.scalar(
            select(func.count())
            .select_from(RetentionOutcome)
            .where(
                RetentionOutcome.action_id
                == actions[0].id
            )
        )

        assert outcome_count == 0


def test_campaign_actions_endpoint(api_context):

    prediction = create_prediction(api_context)

    campaign = create_campaign(
        api_context,
        prediction["batch_id"],
    )

    response = api_context["client"].get(
        f"{PREFIX}/retention/campaigns/"
        f"{campaign['campaign_id']}/actions"
    )

    assert response.status_code == 200

    assert len(response.json()) == 1


def test_historical_campaign_evaluation(api_context):

    prediction = create_prediction(api_context)

    campaign = create_campaign(
        api_context,
        prediction["batch_id"],
    )

    response = api_context["client"].get(
        f"{PREFIX}/retention/campaigns/"
        f"{campaign['campaign_id']}/evaluation",
        params={
            "batch_id": prediction["batch_id"]
        },
    )

    assert response.status_code == 200

    result = response.json()

    assert result["evaluation_type"] == (
        "historical_simulation"
    )

    assert result["actual_churners_selected"] == 1

    assert result["customers_flagged"] == 1

    assert result["net_savings"] == pytest.approx(80.0)


def test_missing_campaign_batch(api_context):

    response = api_context["client"].post(
        f"{PREFIX}/retention/campaigns",
        json={
            "batch_id": 999999999,
            "campaign_name": "Invalid batch",
        },
    )

    assert response.status_code == 404


def test_invalid_campaign_assumptions(api_context):

    response = api_context["client"].post(
        f"{PREFIX}/retention/campaigns",
        json={
            "batch_id": 1,
            "campaign_name": "Invalid capacity",
            "capacity": 1.5,
        },
    )

    assert response.status_code == 422

def test_prediction_batch_listing(api_context):

    prediction = create_prediction(api_context)

    response = api_context["client"].get(
        f"{PREFIX}/analytics/batches"
    )

    assert response.status_code == 200

    result = response.json()

    assert result["total"] >= 1

    batches = {
        batch["id"]: batch
        for batch in result["batches"]
    }

    batch = batches[prediction["batch_id"]]

    assert batch["status"] == "completed"

    assert batch["successful_records"] == 1

    assert batch["model_version"] == "1.0.0"


def test_prediction_batch_pagination(api_context):

    first = create_prediction(api_context)

    second = create_prediction(api_context)

    response = api_context["client"].get(
        f"{PREFIX}/analytics/batches",
        params={
            "offset": 0,
            "limit": 1,
        },
    )

    assert response.status_code == 200

    result = response.json()

    assert len(result["batches"]) == 1

    assert result["batches"][0]["id"] == (
        second["batch_id"]
    )

    response = api_context["client"].get(
        f"{PREFIX}/analytics/batches",
        params={
            "offset": 1,
            "limit": 1,
        },
    )

    assert response.status_code == 200

    assert response.json()["batches"][0]["id"] == (
        first["batch_id"]
    )


def test_prediction_batch_excludes_pending(api_context):

    from src.database.models import PredictionBatch

    with api_context["factory"]() as session:

        batch = PredictionBatch(
            batch_name="Pending test batch",
            status="pending",
            model_version="1.0.0",
            total_records=1,
            successful_records=0,
            failed_records=0,
        )

        session.add(batch)

        session.flush()

        pending_id = batch.id

        session.commit()

    response = api_context["client"].get(
        f"{PREFIX}/analytics/batches"
    )

    assert response.status_code == 200

    assert pending_id not in {
        batch["id"]
        for batch in response.json()["batches"]
    }


@pytest.mark.parametrize(
    "params",
    [
        {"offset": -1},
        {"limit": 0},
        {"limit": 101},
    ],
)
def test_invalid_batch_pagination(
    api_context,
    params,
):

    response = api_context["client"].get(
        f"{PREFIX}/analytics/batches",
        params=params,
    )

    assert response.status_code == 422


def test_complete_retention_workflow(api_context):

    client = api_context["client"]

    # Retrieve customer features.

    response = client.get(
        f"{PREFIX}/customers/"
        f"{api_context['customer_id']}"
    )

    assert response.status_code == 200

    customer = response.json()

    snapshot = customer["latest_snapshot"]

    features = snapshot["features"]

    assert len(features) == 19

    # Generate a stateless prediction.

    response = client.post(
        f"{PREFIX}/predictions/single",
        json=features,
    )

    assert response.status_code == 200

    prediction = response.json()

    # Generate an individual explanation.

    response = client.post(
        f"{PREFIX}/explanations/single",
        json={
            "customer": features,
            "top_n": 5,
        },
    )

    assert response.status_code == 200

    explanation = response.json()

    assert explanation["churn_probability"] == (
        pytest.approx(
            prediction["churn_probability"],
            abs=1e-12,
            rel=0,
        )
    )

    assert len(
        explanation["all_feature_contributions"]
    ) == 26

    assert abs(
        explanation["reconstruction_error"]
    ) < 1e-7

    # Persist prediction and explanations.

    stored = create_prediction(api_context)

    assert stored["explanations_inserted"] == 26

    response = client.get(
        f"{PREFIX}/predictions/"
        f"{stored['prediction_id']}"
    )

    assert response.status_code == 200

    persisted = response.json()

    assert persisted["churn_probability"] == (
        pytest.approx(
            prediction["churn_probability"],
            abs=1e-12,
            rel=0,
        )
    )

    assert persisted["predicted_churn"] == (
        prediction["predicted_churn"]
    )

    # Verify prediction batch analytics.

    response = client.get(
        f"{PREFIX}/analytics/batches/"
        f"{stored['batch_id']}"
    )

    assert response.status_code == 200

    # Generate retention campaign.

    campaign = create_campaign(
        api_context,
        stored["batch_id"],
    )

    assert campaign["status"] == "draft"

    assert campaign["selected_customers"] == 1

    # Verify planned actions.

    response = client.get(
        f"{PREFIX}/retention/campaigns/"
        f"{campaign['campaign_id']}/actions"
    )

    assert response.status_code == 200

    actions = response.json()

    assert len(actions) == 1

    assert actions[0]["status"] == "planned"

    assert actions[0]["prediction_id"] == (
        stored["prediction_id"]
    )

    # Evaluate historical business outcomes.

    response = client.get(
        f"{PREFIX}/retention/campaigns/"
        f"{campaign['campaign_id']}/evaluation",
        params={
            "batch_id": stored["batch_id"],
        },
    )

    assert response.status_code == 200

    evaluation = response.json()

    assert evaluation["evaluation_type"] == (
        "historical_simulation"
    )

    assert evaluation["net_savings"] == (
        pytest.approx(80.0)
    )