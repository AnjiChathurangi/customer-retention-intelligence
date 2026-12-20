import pytest

from decimal import Decimal

from sqlalchemy.orm import sessionmaker

from src.database.models import (
    PredictionBatch,
    ChurnPrediction,
)

from src.database.retention_service import (
    RetentionService,
)

from src.database.repositories.retention_repository import (
    RetentionRepository,
)


pytestmark = pytest.mark.integration


@pytest.fixture
def retention_test_data(
    db_session,
    snapshot_factory,
):

    probabilities = [
        0.90,
        0.80,
        0.60,
        0.40,
        0.05,
    ]

    from datetime import datetime, timezone

    now = datetime.now(timezone.utc)

    batch = PredictionBatch(

        batch_name="Synthetic retention test",

        status="completed",

        model_version="1.0.0",

        total_records=len(probabilities),

        successful_records=len(probabilities),

        failed_records=0,

        started_at=now,

        completed_at=now,
    )

    db_session.add(batch)

    db_session.flush()

    for probability in probabilities:

        snapshot = snapshot_factory(

            observed_churn=(
                probability >= 0.60
            )
        )

        prediction = ChurnPrediction(

            snapshot_id=snapshot.id,

            batch_id=batch.id,

            churn_probability=probability,

            predicted_churn=int(
                probability >= 0.35
            ),

            classification_threshold=0.35,

            model_version="1.0.0",

            model_sha256="a" * 64,
        )

        db_session.add(prediction)

    db_session.flush()

    batch_id = batch.id

    connection = db_session.get_bind()

    # Release the fixture's savepoint while preserving
    # the outer rollback transaction.

    db_session.commit()

    factory = sessionmaker(

        bind=connection,

        autoflush=False,

        expire_on_commit=False,

        join_transaction_mode="create_savepoint",
    )

    return RetentionService(factory), factory, batch_id


def test_campaign_capacity(retention_test_data):

    service, factory, batch_id = retention_test_data

    result = service.create_campaign_from_batch(

        batch_id=batch_id,

        campaign_name="Capacity test",

        capacity=0.40,
    )

    assert result["evaluated_customers"] == 5

    assert result["selected_customers"] == 2

    assert result["status"] == "draft"


def test_campaign_priority_order(retention_test_data):

    service, factory, batch_id = retention_test_data

    result = service.create_campaign_from_batch(

        batch_id=batch_id,

        campaign_name="Priority test",

        capacity=0.40,
    )

    with factory() as session:

        repository = RetentionRepository(session)

        actions = repository.get_campaign_actions(

            result["campaign_id"]
        )

        assert len(actions) == 2

        assert [
            action.priority_rank
            for action in actions
        ] == [1, 2]

        assert (
            actions[0].expected_net_benefit
            == Decimal("71.00")
        )

        assert (
            actions[1].expected_net_benefit
            == Decimal("62.00")
        )

        assert all(
            action.status == "planned"
            for action in actions
        )


def test_zero_capacity(retention_test_data):

    service, factory, batch_id = retention_test_data

    result = service.create_campaign_from_batch(

        batch_id=batch_id,

        campaign_name="Zero capacity test",

        capacity=0,
    )

    assert result["selected_customers"] == 0


def test_negative_benefit_excluded(retention_test_data):

    service, factory, batch_id = retention_test_data

    result = service.create_campaign_from_batch(

        batch_id=batch_id,

        campaign_name="Benefit test",

        capacity=1,
    )

    assert result["selected_customers"] == 4


@pytest.mark.parametrize(
    "parameters",
    [
        {"capacity": -0.1},
        {"capacity": 1.1},
        {"success_rate": -0.1},
        {"success_rate": 1.1},
        {"contact_cost": -1},
        {"churn_loss": -1},
    ],
)
def test_invalid_campaign_parameters(

    retention_test_data,

    parameters,
):

    service, factory, batch_id = retention_test_data

    with pytest.raises(ValueError):

        service.create_campaign_from_batch(

            batch_id=batch_id,

            campaign_name="Invalid test",

            **parameters,
        )


def test_historical_evaluation(retention_test_data):

    service, factory, batch_id = retention_test_data

    result = service.create_campaign_from_batch(

        batch_id=batch_id,

        campaign_name="Historical test",

        capacity=0.40,
    )

    evaluation = service.evaluate_historical_campaign(

        campaign_id=result["campaign_id"],

        batch_id=batch_id,
    )

    assert evaluation["actual_churners_selected"] == 2

    assert evaluation["campaign_cost"] == 20

    assert evaluation["net_savings"] == pytest.approx(160)


def test_unknown_batch(retention_test_data):

    service, factory, batch_id = retention_test_data

    with pytest.raises(ValueError):

        service.create_campaign_from_batch(

            batch_id=-1,

            campaign_name="Unknown batch test",
        )