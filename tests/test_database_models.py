"""Tests for SQLAlchemy database model definitions."""

import pytest

from sqlalchemy import CheckConstraint
from sqlalchemy.dialects import postgresql
from sqlalchemy.orm import configure_mappers
from sqlalchemy.schema import CreateTable

from src.database.models import (

    Base,

    Customer,

    CustomerSnapshot,

    PredictionBatch,

    ChurnPrediction,

    PredictionExplanation,

    RetentionCampaign,

    RetentionAction,

    RetentionOutcome,
)


MODELS = [

    Customer,

    CustomerSnapshot,

    PredictionBatch,

    ChurnPrediction,

    PredictionExplanation,

    RetentionCampaign,

    RetentionAction,

    RetentionOutcome,
]


def test_orm_mappers_configure():

    configure_mappers()


def test_expected_table_count():

    assert len(Base.metadata.tables) == 8


@pytest.mark.parametrize("model", MODELS)
def test_table_schema(model):

    assert model.__table__.schema == "retention"


@pytest.mark.parametrize("model", MODELS)
def test_primary_key(model):

    primary_keys = list(
        model.__table__.primary_key.columns
    )

    assert len(primary_keys) == 1

    assert primary_keys[0].name == "id"


@pytest.mark.parametrize("model", MODELS)
def test_postgresql_ddl_compilation(model):

    ddl = str(

        CreateTable(
            model.__table__
        ).compile(

            dialect=postgresql.dialect()
        )
    )

    assert "CREATE TABLE" in ddl

    assert f"retention.{model.__tablename__}" in ddl


def test_foreign_key_count():

    foreign_keys = [

        foreign_key

        for table in Base.metadata.tables.values()

        for foreign_key in table.foreign_keys
    ]

    assert len(foreign_keys) == 7


def test_foreign_key_delete_restrictions():

    for table in Base.metadata.tables.values():

        for foreign_key in table.foreign_keys:

            assert foreign_key.ondelete == "RESTRICT"


def test_constraint_names():

    for table in Base.metadata.tables.values():

        for constraint in table.constraints:

            assert constraint.name is not None


def test_customer_external_id_unique():

    assert Customer.__table__.c.customer_id.unique


def test_total_charges_nullable():

    assert CustomerSnapshot.__table__.c.total_charges.nullable


def test_monthly_charges_required():

    assert not (
        CustomerSnapshot.__table__.c.monthly_charges.nullable
    )


def test_historical_churn_nullable():

    assert (
        CustomerSnapshot.__table__.c.observed_churn.nullable
    )


def test_individual_prediction_batch_optional():

    assert ChurnPrediction.__table__.c.batch_id.nullable


def test_prediction_probability_constraint():

    constraint_names = {

        constraint.name

        for constraint
        in ChurnPrediction.__table__.constraints

        if isinstance(constraint, CheckConstraint)
    }

    assert (
        "ck_churn_predictions_probability_valid"
        in constraint_names
    )


def test_prediction_classification_constraint():

    constraint_names = {

        constraint.name

        for constraint
        in ChurnPrediction.__table__.constraints
    }

    assert (
        "ck_churn_predictions_classification_consistent"
        in constraint_names
    )


@pytest.mark.parametrize(

    "classification, expected_label",

    [
        (0, "No Churn"),
        (1, "Churn"),
    ],
)
def test_prediction_label(
    classification,
    expected_label,
):

    prediction = ChurnPrediction(
        predicted_churn=classification
    )

    assert prediction.prediction_label == expected_label


def test_customer_snapshot_relationship():

    customer = Customer(
        customer_id="SYNTHETIC-001"
    )

    snapshot = CustomerSnapshot()

    customer.snapshots.append(snapshot)

    assert snapshot.customer is customer


def test_prediction_explanation_relationship():

    prediction = ChurnPrediction()

    explanation = PredictionExplanation()

    prediction.explanations.append(explanation)

    assert explanation.prediction is prediction


def test_campaign_action_relationship():

    campaign = RetentionCampaign()

    action = RetentionAction()

    campaign.actions.append(action)

    assert action.campaign is campaign