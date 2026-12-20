"""Reusable fixtures for PostgreSQL integration tests."""

import os

from dataclasses import replace
from uuid import uuid4

import pytest

from sqlalchemy import text
from sqlalchemy.orm import Session

from src.database.config import (
    load_database_settings,
)

from src.database.connection import (
    create_database_engine,
    check_database_connection,
)

from src.database.models import (
    Customer,
    CustomerSnapshot,
)


TEST_DATABASE_NAME = "customer_retention_test"

EXPECTED_REVISION = "f9c0918605ba"

@pytest.fixture(scope="session", autouse=True)
def require_integration_opt_in():
    """Require explicit permission to run database tests."""

    if os.getenv("RUN_DB_INTEGRATION_TESTS") != "1":

        pytest.skip(
            "Set RUN_DB_INTEGRATION_TESTS=1 "
            "to enable PostgreSQL integration tests."
        )


@pytest.fixture(scope="session")
def test_application_settings():
    """Create isolated application database settings."""

    settings = load_database_settings(
        role="application"
    )

    return replace(

        settings,

        database=TEST_DATABASE_NAME,
    )


@pytest.fixture(scope="session")
def test_migration_settings():
    """Create isolated migration database settings."""

    settings = load_database_settings(
        role="migration"
    )

    return replace(

        settings,

        database=TEST_DATABASE_NAME,
    )


def validate_test_engine(engine, expected_role):
    """Prevent integration tests from using unsafe targets."""

    connection_info = check_database_connection(
        engine
    )

    if (
        connection_info["database"]
        != TEST_DATABASE_NAME
    ):

        raise RuntimeError(
            "Integration tests require "
            "customer_retention_test."
        )

    if (
        connection_info["connected_role"]
        != expected_role
    ):

        raise RuntimeError(
            "Unexpected integration testing role."
        )


@pytest.fixture(scope="session")
def migration_engine(test_migration_settings, require_integration_opt_in,):
    """Create and validate the test migration engine."""

    engine = create_database_engine(
        test_migration_settings
    )

    try:

        validate_test_engine(

            engine,

            expected_role="retention_owner",
        )

        with engine.connect() as connection:

            revision = connection.execute(

                text("""

                    SELECT version_num

                    FROM retention.alembic_version

                """)
            ).scalar_one()

        if revision != EXPECTED_REVISION:

            raise RuntimeError(
                "Unexpected test database revision."
            )

        yield engine

    finally:

        engine.dispose()


@pytest.fixture(scope="session")
def application_engine(
    test_application_settings,
    migration_engine,
):
    """Create and validate the test application engine."""

    engine = create_database_engine(
        test_application_settings
    )

    try:

        validate_test_engine(

            engine,

            expected_role="retention_app",
        )

        yield engine

    finally:

        engine.dispose()


@pytest.fixture
def db_session(application_engine):
    """Provide an isolated application database session."""

    with application_engine.connect() as connection:

        transaction = connection.begin()

        session = Session(

            bind=connection,

            autoflush=False,

            expire_on_commit=False,

            join_transaction_mode="create_savepoint",
        )

        try:

            yield session

        finally:

            try:

                session.close()

            finally:

                if transaction.is_active:

                    transaction.rollback()


@pytest.fixture
def customer_factory(db_session):
    """Create unique synthetic customer records."""

    def create_customer(**overrides):

        values = {

            "customer_id": (
                f"TEST-{uuid4().hex}"
            ),
        }

        values.update(overrides)

        customer = Customer(**values)

        db_session.add(customer)

        db_session.flush()

        return customer

    return create_customer


@pytest.fixture
def snapshot_factory(
    db_session,
    customer_factory,
):
    """Create synthetic customer snapshots."""

    def create_snapshot(
        customer=None,
        **overrides,
    ):

        if customer is None:

            customer = customer_factory()

        values = {

            "customer_id": customer.id,

            "gender": "Female",

            "senior_citizen": 0,

            "partner": "No",

            "dependents": "No",

            "tenure": 12,

            "phone_service": "Yes",

            "multiple_lines": "No",

            "internet_service": "Fiber optic",

            "online_security": "No",

            "online_backup": "Yes",

            "device_protection": "No",

            "tech_support": "No",

            "streaming_tv": "Yes",

            "streaming_movies": "No",

            "contract": "Month-to-month",

            "paperless_billing": "Yes",

            "payment_method": "Electronic check",

            "monthly_charges": 85.50,

            "total_charges": 1026.00,

            "data_source": "synthetic_test",

            "observed_churn": None,

            "dataset_partition": None,
        }

        values.update(overrides)

        snapshot = CustomerSnapshot(
            **values
        )

        db_session.add(snapshot)

        db_session.flush()

        return snapshot

    return create_snapshot