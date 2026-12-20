"""Verify database transaction and session management."""

from uuid import uuid4

import pytest

from sqlalchemy import select, text
from sqlalchemy.exc import IntegrityError

from src.database.connection import (
    create_session_factory,
    session_scope,
)

from src.database.models import Customer


pytestmark = pytest.mark.integration


def test_session_flush_generates_identity(
    db_session,
):

    customer = Customer(

        customer_id=f"TEST-{uuid4().hex}"
    )

    db_session.add(customer)

    assert customer.id is None

    db_session.flush()

    assert customer.id is not None


def test_session_rollback_removes_record(
    db_session,
    customer_factory,
):

    customer = customer_factory()

    identifier = customer.customer_id

    db_session.rollback()

    result = db_session.scalar(

        select(Customer).where(

            Customer.customer_id == identifier
        )
    )

    assert result is None


def test_savepoint_commit_preserves_record(
    db_session,
    customer_factory,
):

    customer = customer_factory()

    identifier = customer.customer_id

    db_session.commit()

    result = db_session.scalar(

        select(Customer).where(

            Customer.customer_id == identifier
        )
    )

    assert result is not None


def test_uncommitted_record_not_visible(
    db_session,
    customer_factory,
    application_engine,
):

    customer = customer_factory()

    identifier = customer.customer_id

    with application_engine.connect() as connection:

        count = connection.execute(

            text(
                "SELECT COUNT(*) "
                "FROM retention.customers "
                "WHERE customer_id = :identifier"
            ),

            {"identifier": identifier},

        ).scalar_one()

    assert count == 0


def test_session_recovery_after_integrity_error(
    db_session,
    customer_factory,
):

    customer = customer_factory()

    identifier = customer.customer_id

    with pytest.raises(IntegrityError):

        customer_factory(

            customer_id=identifier
        )

    db_session.rollback()

    recovered_customer = customer_factory()

    assert recovered_customer.id is not None


@pytest.fixture
def committed_customer_identifier(
    migration_engine,
):
    """Provide a unique identifier with explicit cleanup."""

    identifier = (
        f"TEST-{uuid4().hex}"
    )

    yield identifier

    with migration_engine.begin() as connection:

        connection.execute(

            text(
                "DELETE FROM retention.customers "
                "WHERE customer_id = :identifier"
            ),

            {"identifier": identifier},
        )


def test_session_scope_commits_successful_operation(
    application_engine,
    committed_customer_identifier,
):

    session_factory = create_session_factory(
        application_engine
    )

    identifier = committed_customer_identifier

    with session_scope(session_factory) as session:

        customer = Customer(

            customer_id=identifier
        )

        session.add(customer)

    with session_factory() as verification_session:

        result = verification_session.scalar(

            select(Customer).where(

                Customer.customer_id == identifier
            )
        )

        assert result is not None


def test_session_scope_rolls_back_exception(
    application_engine,
    committed_customer_identifier,
):

    session_factory = create_session_factory(
        application_engine
    )

    identifier = committed_customer_identifier

    with pytest.raises(
        RuntimeError,
        match="Synthetic transaction failure",
    ):

        with session_scope(session_factory) as session:

            customer = Customer(

                customer_id=identifier
            )

            session.add(customer)

            session.flush()

            raise RuntimeError(
                "Synthetic transaction failure"
            )

    with session_factory() as verification_session:

        result = verification_session.scalar(

            select(Customer).where(

                Customer.customer_id == identifier
            )
        )

        assert result is None


def test_session_scope_rolls_back_integrity_error(
    application_engine,
    committed_customer_identifier,
):

    session_factory = create_session_factory(
        application_engine
    )

    identifier = committed_customer_identifier

    with pytest.raises(IntegrityError) as error:

        with session_scope(session_factory) as session:

            first = Customer(

                customer_id=identifier
            )

            session.add(first)

            session.flush()

            duplicate = Customer(

                customer_id=identifier
            )

            session.add(duplicate)

            session.flush()

    assert error.value.orig.sqlstate == "23505"

    with session_factory() as verification_session:

        result = verification_session.scalar(

            select(Customer).where(

                Customer.customer_id == identifier
            )
        )

        assert result is None


def test_outer_transaction_rolls_back_savepoint_commit(
    application_engine,
):

    from sqlalchemy.orm import Session

    identifier = (
        f"TEST-{uuid4().hex}"
    )

    with application_engine.connect() as connection:

        transaction = connection.begin()

        try:

            with Session(

                bind=connection,

                join_transaction_mode="create_savepoint",

            ) as session:

                customer = Customer(

                    customer_id=identifier
                )

                session.add(customer)

                session.commit()

        finally:

            if transaction.is_active:

                transaction.rollback()

    with application_engine.connect() as connection:

        count = connection.execute(

            text(
                "SELECT COUNT(*) "
                "FROM retention.customers "
                "WHERE customer_id = :identifier"
            ),

            {"identifier": identifier},

        ).scalar_one()

    assert count == 0