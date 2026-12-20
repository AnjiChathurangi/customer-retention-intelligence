"""Verify actual PostgreSQL constraint enforcement."""

from decimal import Decimal

import pytest

from sqlalchemy import select

from sqlalchemy.exc import IntegrityError

from src.database.models import (
    Customer,
    CustomerSnapshot,
    ChurnPrediction,
    PredictionExplanation,
    PredictionBatch,
    RetentionCampaign,
    RetentionAction,
    RetentionOutcome,
)

from datetime import datetime, timezone


pytestmark = pytest.mark.integration


def assert_sqlstate(error, expected):
    """Verify the PostgreSQL error category."""

    assert error.value.orig.sqlstate == expected


def test_customer_insert(
    db_session,
    customer_factory,
):

    customer = customer_factory()

    result = db_session.get(

        Customer,

        customer.id,
    )

    assert result is not None

    assert result.customer_id == (
        customer.customer_id
    )


def test_customer_identity_generated(
    customer_factory,
):

    customer = customer_factory()

    assert isinstance(customer.id, int)

    assert customer.id > 0


def test_customer_timestamp_generated(
    customer_factory,
):

    customer = customer_factory()

    assert customer.created_at is not None

    assert customer.created_at.tzinfo is not None


def test_duplicate_customer_rejected(
    db_session,
    customer_factory,
):

    customer = customer_factory()

    with pytest.raises(IntegrityError) as error:

        customer_factory(

            customer_id=customer.customer_id
        )

    assert_sqlstate(error, "23505")

    db_session.rollback()


@pytest.mark.parametrize(
    "customer_id",
    ["", "   "],
)
def test_empty_customer_identifier_rejected(
    db_session,
    customer_factory,
    customer_id,
):

    with pytest.raises(IntegrityError) as error:

        customer_factory(
            customer_id=customer_id
        )

    assert_sqlstate(error, "23514")

    db_session.rollback()


def test_valid_snapshot_insert(
    db_session,
    snapshot_factory,
):

    snapshot = snapshot_factory()

    result = db_session.get(

        CustomerSnapshot,

        snapshot.id,
    )

    assert result.tenure == 12

    assert result.monthly_charges == Decimal(
        "85.50"
    )


@pytest.mark.parametrize(
    "overrides",
    [

        {"tenure": -1},

        {"senior_citizen": 2},

        {"monthly_charges": -10},

        {"total_charges": -100},

        {"dataset_partition": "invalid"},

        {
            "tenure": 12,
            "total_charges": None,
        },
    ],
)
def test_invalid_snapshot_rejected(
    db_session,
    snapshot_factory,
    overrides,
):

    with pytest.raises(IntegrityError) as error:

        snapshot_factory(**overrides)

    assert_sqlstate(error, "23514")

    db_session.rollback()


def test_zero_tenure_missing_charges_allowed(
    snapshot_factory,
):

    snapshot = snapshot_factory(

        tenure=0,

        total_charges=None,
    )

    assert snapshot.tenure == 0

    assert snapshot.total_charges is None


def test_unknown_category_preserved(
    snapshot_factory,
):

    snapshot = snapshot_factory(

        contract="New contract type"
    )

    assert snapshot.contract == (
        "New contract type"
    )


def test_snapshot_foreign_key_enforced(
    db_session,
    snapshot_factory,
):

    with pytest.raises(IntegrityError) as error:

        snapshot_factory(

            customer_id=-1
        )

    assert_sqlstate(error, "23503")

    db_session.rollback()


def test_customer_snapshot_relationship(
    db_session,
    customer_factory,
    snapshot_factory,
):

    customer = customer_factory()

    first = snapshot_factory(

        customer=customer,

        tenure=12,
    )

    second = snapshot_factory(

        customer=customer,

        tenure=24,
    )

    snapshots = db_session.scalars(

        select(CustomerSnapshot).where(

            CustomerSnapshot.customer_id
            == customer.id
        )

    ).all()

    assert len(snapshots) == 2

    assert {s.id for s in snapshots} == {

        first.id,

        second.id,
    }


def build_prediction(snapshot, **overrides):
    """Build a synthetic prediction for constraint tests."""

    values = {

        "snapshot_id": snapshot.id,

        "churn_probability": 0.60,

        "predicted_churn": 1,

        "classification_threshold": 0.35,

        "model_version": "1.0.0",

        "model_sha256": "a" * 64,
    }

    values.update(overrides)

    return ChurnPrediction(**values)


def test_valid_prediction_insert(
    db_session,
    snapshot_factory,
):

    snapshot = snapshot_factory()

    prediction = build_prediction(
        snapshot
    )

    db_session.add(prediction)

    db_session.flush()

    assert prediction.id is not None

    assert prediction.prediction_label == "Churn"


@pytest.mark.parametrize(
    "overrides",
    [

        {"churn_probability": -0.10},

        {"churn_probability": 1.10},

        {"classification_threshold": -0.10},

        {"classification_threshold": 1.10},

        {"predicted_churn": 2},

        {"predicted_churn": 0},

        {"model_sha256": "invalid"},

        {"reconstruction_error": -0.01},

        {
            "reference_probability_from_log_odds":
                1.10
        },
    ],
)
def test_invalid_prediction_rejected(
    db_session,
    snapshot_factory,
    overrides,
):

    snapshot = snapshot_factory()

    prediction = build_prediction(

        snapshot,

        **overrides,
    )

    db_session.add(prediction)

    with pytest.raises(IntegrityError) as error:

        db_session.flush()

    assert_sqlstate(error, "23514")

    db_session.rollback()


def test_prediction_threshold_boundary(
    db_session,
    snapshot_factory,
):

    snapshot = snapshot_factory()

    prediction = build_prediction(

        snapshot,

        churn_probability=0.35,

        predicted_churn=1,
    )

    db_session.add(prediction)

    db_session.flush()

    assert prediction.id is not None


@pytest.mark.parametrize(
    "overrides",
    [

        {"status": "invalid"},

        {"total_records": -1},

        {"successful_records": -1},

        {"failed_records": -1},

        {
            "total_records": 10,
            "successful_records": 8,
            "failed_records": 5,
        },

        {"status": "completed"},
    ],
)
def test_invalid_prediction_batch_rejected(
    db_session,
    overrides,
):

    values = {

        "batch_name": "Synthetic batch",

        "model_version": "1.0.0",

        "total_records": 10,
    }

    values.update(overrides)

    batch = PredictionBatch(**values)

    db_session.add(batch)

    with pytest.raises(IntegrityError) as error:

        db_session.flush()

    assert_sqlstate(error, "23514")

    db_session.rollback()


@pytest.mark.parametrize(
    "overrides",
    [

        {"status": "invalid"},

        {"churn_loss": -300},

        {"contact_cost": -10},

        {"success_rate": 1.10},

        {"capacity": -0.10},

        {"capacity": 1.10},
    ],
)
def test_invalid_campaign_rejected(
    db_session,
    overrides,
):

    values = {

        "campaign_name": "Synthetic campaign",
    }

    values.update(overrides)

    campaign = RetentionCampaign(**values)

    db_session.add(campaign)

    with pytest.raises(IntegrityError) as error:

        db_session.flush()

    assert_sqlstate(error, "23514")

    db_session.rollback()


@pytest.mark.parametrize(
    "overrides",
    [

        {
            "direction": "Risk decreasing",
            "contribution": 0.50,
        },

        {
            "direction": "Risk increasing",
            "contribution": -0.50,
        },

        {
            "direction": "Neutral",
            "contribution": 0.50,
        },

        {"rank": 0},

        {"contribution": float("inf")},

        {"contribution": float("nan")},
    ],
)
def test_invalid_explanation_rejected(
    db_session,
    snapshot_factory,
    overrides,
):

    snapshot = snapshot_factory()

    prediction = build_prediction(
        snapshot
    )

    db_session.add(prediction)

    db_session.flush()

    values = {

        "prediction_id": prediction.id,

        "feature_name": "tenure",

        "display_name": "Customer tenure",

        "feature_value": "12 months",

        "contribution": 0.50,

        "contribution_unit": (
            "calibrated_log_odds"
        ),

        "direction": "Risk increasing",

        "rank": 1,
    }

    values.update(overrides)

    explanation = PredictionExplanation(
        **values
    )

    db_session.add(explanation)

    with pytest.raises(IntegrityError) as error:

        db_session.flush()

    assert_sqlstate(error, "23514")

    db_session.rollback()


def create_retention_action(
    db_session,
    snapshot_factory,
    **overrides,
):
    """Create a synthetic retention action."""

    snapshot = snapshot_factory()

    prediction = build_prediction(
        snapshot
    )

    campaign = RetentionCampaign(

        campaign_name="Synthetic campaign"
    )

    db_session.add_all([

        prediction,

        campaign,
    ])

    db_session.flush()

    values = {

        "campaign_id": campaign.id,

        "prediction_id": prediction.id,

        "action_type": "Customer contact",

        "status": "planned",

        "priority_rank": 1,

        "expected_net_benefit": Decimal(
            "44.00"
        ),
    }

    values.update(overrides)

    action = RetentionAction(**values)

    db_session.add(action)

    db_session.flush()

    return action


def test_valid_retention_action(
    db_session,
    snapshot_factory,
):

    action = create_retention_action(

        db_session,

        snapshot_factory,
    )

    assert action.id is not None

    assert action.status == "planned"

    assert action.priority_rank == 1


@pytest.mark.parametrize(
    "overrides",
    [

        {"status": "invalid"},

        {"priority_rank": 0},

        {"priority_rank": -1},

        {"actual_contact_cost": -10},

        {"status": "executed"},
    ],
)
def test_invalid_retention_action_rejected(
    db_session,
    snapshot_factory,
    overrides,
):

    with pytest.raises(IntegrityError) as error:

        create_retention_action(

            db_session,

            snapshot_factory,

            **overrides,
        )

    assert_sqlstate(error, "23514")

    db_session.rollback()


def test_duplicate_campaign_prediction_rejected(
    db_session,
    snapshot_factory,
):

    action = create_retention_action(

        db_session,

        snapshot_factory,
    )

    duplicate = RetentionAction(

        campaign_id=action.campaign_id,

        prediction_id=action.prediction_id,

        action_type="Follow-up contact",

        priority_rank=2,

        expected_net_benefit=Decimal("44.00"),
    )

    db_session.add(duplicate)

    with pytest.raises(IntegrityError) as error:

        db_session.flush()

    assert_sqlstate(error, "23505")

    db_session.rollback()


def test_executed_action_with_timestamp_allowed(
    db_session,
    snapshot_factory,
):

    action = create_retention_action(

        db_session,

        snapshot_factory,

        status="executed",

        executed_at=datetime.now(
            timezone.utc
        ),
    )

    assert action.status == "executed"

    assert action.executed_at is not None


@pytest.mark.parametrize(
    "status, observed_churn",
    [

        ("retained", False),

        ("churned", True),

        ("unknown", None),
    ],
)
def test_valid_retention_outcome(
    db_session,
    snapshot_factory,
    status,
    observed_churn,
):

    action = create_retention_action(

        db_session,

        snapshot_factory,

        status="executed",

        executed_at=datetime.now(
            timezone.utc
        ),
    )

    outcome = RetentionOutcome(

        action_id=action.id,

        outcome_status=status,

        observed_churn=observed_churn,

        observed_at=datetime.now(
            timezone.utc
        ),
    )

    db_session.add(outcome)

    db_session.flush()

    assert outcome.id is not None

    assert outcome.outcome_status == status

    assert outcome.observed_churn is observed_churn


@pytest.mark.parametrize(
    "status, observed_churn",
    [

        ("retained", True),

        ("retained", None),

        ("churned", False),

        ("churned", None),

        ("unknown", True),

        ("unknown", False),

        ("invalid", None),
    ],
)
def test_invalid_retention_outcome_rejected(
    db_session,
    snapshot_factory,
    status,
    observed_churn,
):

    action = create_retention_action(

        db_session,

        snapshot_factory,
    )

    outcome = RetentionOutcome(

        action_id=action.id,

        outcome_status=status,

        observed_churn=observed_churn,

        observed_at=datetime.now(
            timezone.utc
        ),
    )

    db_session.add(outcome)

    with pytest.raises(IntegrityError) as error:

        db_session.flush()

    assert_sqlstate(error, "23514")

    db_session.rollback()


def test_outcome_foreign_key_enforced(
    db_session,
):

    outcome = RetentionOutcome(

        action_id=-1,

        outcome_status="unknown",

        observed_churn=None,

        observed_at=datetime.now(
            timezone.utc
        ),
    )

    db_session.add(outcome)

    with pytest.raises(IntegrityError) as error:

        db_session.flush()

    assert_sqlstate(error, "23503")

    db_session.rollback()