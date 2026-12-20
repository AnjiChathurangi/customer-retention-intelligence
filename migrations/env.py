"""Alembic migration environment for PostgreSQL."""

from logging.config import fileConfig

from alembic import context

from sqlalchemy import create_engine, pool, text

from src.database.config import load_database_settings

from src.database.models import Base, SCHEMA


config = context.config


if config.config_file_name is not None:

    fileConfig(config.config_file_name)


target_metadata = Base.metadata


ALLOWED_DATABASES = {

    "customer_retention",

    "customer_retention_test",

    "customer_retention_demo",
}


def get_migration_settings():
    """Load and validate migration database settings."""

    settings = load_database_settings(
        role="migration"
    )

    if settings.database not in ALLOWED_DATABASES:

        raise ValueError(
            "Migrations are restricted to customer "
            "retention development and test databases."
        )

    if settings.username != "retention_owner":

        raise ValueError(
            "Migrations require the retention_owner role."
        )

    return settings


def include_name(name, type_, parent_names):
    """Restrict autogeneration to the application schema."""

    if type_ == "schema":

        return name == SCHEMA

    if type_ == "table":

        return (
            parent_names.get("schema_name")
            == SCHEMA
        )

    return True


def configure_migration_context(**kwargs):
    """Configure common Alembic migration options."""

    context.configure(

        target_metadata=target_metadata,

        include_schemas=True,

        include_name=include_name,

        version_table="alembic_version",

        version_table_schema=SCHEMA,

        compare_type=True,

        compare_server_default=True,

        **kwargs,
    )


def run_migrations_offline() -> None:
    """Generate migration SQL without connecting to PostgreSQL."""

    settings = get_migration_settings()

    configure_migration_context(

        url=settings.create_url(),

        literal_binds=True,

        dialect_opts={
            "paramstyle": "named"
        },
    )

    with context.begin_transaction():

        context.run_migrations()


def run_migrations_online() -> None:
    """Execute migrations against PostgreSQL."""

    settings = get_migration_settings()

    engine = create_engine(

        settings.create_url(),

        poolclass=pool.NullPool,

        connect_args={
            "connect_timeout": 5
        },

        echo=False,
    )

    try:

        with engine.connect() as connection:

            identity = connection.execute(

                text("""

                    SELECT

                        current_database(),

                        current_user

                """)
            ).one()

            if identity[0] != settings.database:

                raise RuntimeError(
                    "Unexpected migration database."
                )

            if identity[1] != settings.username:

                raise RuntimeError(
                    "Unexpected migration role."
                )

            connection.rollback()

            configure_migration_context(
                connection=connection
            )

            with context.begin_transaction():

                context.run_migrations()

    finally:

        engine.dispose()


if context.is_offline_mode():

    run_migrations_offline()

else:

    run_migrations_online()