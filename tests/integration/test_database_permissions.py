"""Verify PostgreSQL application permission enforcement."""

import pytest

from sqlalchemy import text
from sqlalchemy.exc import DBAPIError


pytestmark = pytest.mark.integration


APPLICATION_TABLES = (
    "customers",
    "customer_snapshots",
    "prediction_batches",
    "churn_predictions",
    "prediction_explanations",
    "retention_campaigns",
    "retention_actions",
    "retention_outcomes",
)


IMMUTABLE_TABLES = (
    "customer_snapshots",
    "churn_predictions",
    "prediction_explanations",
    "retention_outcomes",
)


MUTABLE_TABLES = (
    "customers",
    "prediction_batches",
    "retention_campaigns",
    "retention_actions",
)


def assert_permission_denied(db_session, statement):
    """Verify that PostgreSQL rejects an operation."""

    with pytest.raises(DBAPIError) as error:

        db_session.execute(
            text(statement)
        )

    assert error.value.orig.sqlstate == "42501"

    db_session.rollback()


def test_application_role_identity(db_session):

    role = db_session.execute(

        text("SELECT current_user")

    ).scalar_one()

    assert role == "retention_app"


def test_application_database_identity(db_session):

    database = db_session.execute(

        text("SELECT current_database()")

    ).scalar_one()

    assert database == "customer_retention_test"


@pytest.mark.parametrize(
    "table",
    APPLICATION_TABLES,
)
def test_application_can_select(
    db_session,
    table,
):

    count = db_session.execute(

        text(
            f"SELECT COUNT(*) "
            f"FROM retention.{table}"
        )

    ).scalar_one()

    assert count >= 0


@pytest.mark.parametrize(
    "table",
    IMMUTABLE_TABLES,
)
def test_historical_update_denied(
    db_session,
    table,
):

    assert_permission_denied(

        db_session,

        f"UPDATE retention.{table} "
        f"SET id = id WHERE FALSE",
    )


@pytest.mark.parametrize(
    "table",
    MUTABLE_TABLES,
)
def test_operational_update_allowed(
    db_session,
    table,
):

    result = db_session.execute(

        text(
            f"UPDATE retention.{table} "
            f"SET id = id WHERE FALSE"
        )
    )

    assert result.rowcount == 0


@pytest.mark.parametrize(
    "table",
    APPLICATION_TABLES,
)
def test_application_delete_denied(
    db_session,
    table,
):

    assert_permission_denied(

        db_session,

        f"DELETE FROM retention.{table} "
        f"WHERE FALSE",
    )


def test_application_truncate_denied(db_session):

    assert_permission_denied(

        db_session,

        "TRUNCATE TABLE retention.retention_outcomes",
    )


@pytest.mark.parametrize(
    "statement",
    [

        "SELECT * FROM retention.alembic_version",

        "INSERT INTO retention.alembic_version "
        "(version_num) VALUES ('synthetic')",

        "UPDATE retention.alembic_version "
        "SET version_num = 'synthetic' WHERE FALSE",

        "DELETE FROM retention.alembic_version "
        "WHERE FALSE",
    ],
)
def test_migration_history_protected(
    db_session,
    statement,
):

    assert_permission_denied(

        db_session,

        statement,
    )


def test_application_create_table_denied(db_session):

    assert_permission_denied(

        db_session,

        "CREATE TABLE retention.permission_test "
        "(id INTEGER)",
    )


def test_application_alter_table_denied(db_session):

    assert_permission_denied(

        db_session,

        "ALTER TABLE retention.customers "
        "ADD COLUMN permission_test INTEGER",
    )


def test_application_customer_insert_allowed(
    customer_factory,
):

    customer = customer_factory()

    assert customer.id is not None


def test_application_customer_update_allowed(
    db_session,
    customer_factory,
):

    customer = customer_factory()

    new_identifier = (
        f"{customer.customer_id}-U"
    )

    customer.customer_id = new_identifier

    db_session.flush()

    result = db_session.execute(

        text(
            "SELECT customer_id "
            "FROM retention.customers "
            "WHERE id = :id"
        ),

        {"id": customer.id},

    ).scalar_one()

    assert result == new_identifier