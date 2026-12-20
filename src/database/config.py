"""Database configuration and connection URL management."""

import os

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from dotenv import dotenv_values
from sqlalchemy.engine import URL


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_ENV_PATH = PROJECT_ROOT / ".env"

DatabaseRole = Literal["application", "migration"]


@dataclass(frozen=True)
class DatabaseSettings:
    """Validated PostgreSQL connection settings."""

    host: str

    port: int

    database: str

    schema: str

    username: str

    password: str = field(repr=False)

    def __post_init__(self):

        required_fields = {

            "host": self.host,

            "database": self.database,

            "schema": self.schema,

            "username": self.username,

            "password": self.password,
        }

        for name, value in required_fields.items():

            if not isinstance(value, str) or not value.strip():

                raise ValueError(
                    f"Database setting '{name}' is required."
                )

        if (
            isinstance(self.port, bool)
            or not isinstance(self.port, int)
            or not 1 <= self.port <= 65535
        ):

            raise ValueError(
                "Database port must be between 1 and 65535."
            )

        if self.schema != "retention":

            raise ValueError(
                "Expected database schema: retention."
            )

        if self.password.startswith("replace_with_"):

            raise ValueError(
                "Database password placeholder must be replaced."
            )

    def create_url(self) -> URL:
        """Construct a SQLAlchemy PostgreSQL connection URL."""

        return URL.create(

            drivername="postgresql+psycopg",

            username=self.username,

            password=self.password,

            host=self.host,

            port=self.port,

            database=self.database,
        )


def load_database_settings(
    role: DatabaseRole = "application",
    env_path: Path = DEFAULT_ENV_PATH,
) -> DatabaseSettings:
    """Load database settings with environment precedence."""

    if role not in {"application", "migration"}:

        raise ValueError(
            f"Unsupported database role: {role}"
        )

    configuration = {

        **dotenv_values(env_path, interpolate=False),

        **os.environ,
    }

    if role == "application":

        username_key = "DB_USER"

        password_key = "DB_PASSWORD"

    else:

        username_key = "DB_MIGRATION_USER"

        password_key = "DB_MIGRATION_PASSWORD"

    try:

        port = int(
            configuration.get("DB_PORT", "5432")
        )

    except (TypeError, ValueError) as error:

        raise ValueError(
            "DB_PORT must be an integer."
        ) from error

    return DatabaseSettings(

        host=configuration.get(
            "DB_HOST",
            "127.0.0.1",
        ),

        port=port,

        database=configuration.get(
            "DB_NAME",
            "customer_retention",
        ),

        schema=configuration.get(
            "DB_SCHEMA",
            "retention",
        ),

        username=configuration.get(username_key),

        password=configuration.get(password_key),
    )