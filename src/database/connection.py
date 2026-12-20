"""SQLAlchemy engine and database session management."""

from collections.abc import Iterator
from contextlib import contextmanager

from sqlalchemy import create_engine, text

from sqlalchemy.engine import Engine

from sqlalchemy.orm import Session, sessionmaker

from src.database.config import (
    DatabaseSettings,
    load_database_settings,
)


def create_database_engine(
    settings: DatabaseSettings | None = None,
) -> Engine:
    """Create a configured PostgreSQL engine."""

    if settings is None:

        settings = load_database_settings(
            role="application"
        )

    return create_engine(

        settings.create_url(),

        pool_pre_ping=True,

        pool_size=5,

        max_overflow=5,

        pool_timeout=30,

        pool_recycle=1800,

        connect_args={

            "connect_timeout": 5,
        },

        echo=False,
    )


def create_session_factory(
    engine: Engine,
) -> sessionmaker[Session]:
    """Create a reusable SQLAlchemy session factory."""

    return sessionmaker(

        bind=engine,

        autoflush=False,

        expire_on_commit=False,
    )


@contextmanager
def session_scope(
    session_factory: sessionmaker[Session],
) -> Iterator[Session]:
    """Manage database transactions and session cleanup."""

    session = session_factory()

    try:

        yield session

        session.commit()

    except BaseException:

        session.rollback()

        raise

    finally:

        session.close()


def check_database_connection(
    engine: Engine,
) -> dict:
    """Verify database connectivity and connection identity."""

    with engine.connect() as connection:

        result = connection.execute(

            text("""

                SELECT

                    current_database() AS database,

                    current_user AS connected_role,

                    current_setting(
                        'server_version'
                    ) AS postgresql_version

            """)
        ).mappings().one()

    return dict(result)