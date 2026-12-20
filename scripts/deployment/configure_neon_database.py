"""Initialize the dedicated Neon demonstration database."""

import os
import secrets

from getpass import getpass

import psycopg

from psycopg import sql

from alembic import command
from alembic.config import Config


DATABASE = "customer_retention_demo"

ADMIN_ROLE = "neondb_owner"

MIGRATION_ROLE = "retention_owner"

APPLICATION_ROLE = "retention_app"


def connect(host, username, password):

    return psycopg.connect(
        host=host,
        port=5432,
        dbname=DATABASE,
        user=username,
        password=password,
        sslmode="require",
        channel_binding="require",
        connect_timeout=15,
    )


def create_roles(host, admin_password):

    with connect(
        host,
        ADMIN_ROLE,
        admin_password,
    ) as connection:

        identity = connection.execute(
            "SELECT current_database(), current_user"
        ).fetchone()

        if identity != (DATABASE, ADMIN_ROLE):

            raise RuntimeError(
                "Unexpected cloud database identity."
            )

        for role in [
            MIGRATION_ROLE,
            APPLICATION_ROLE,
        ]:

            exists = connection.execute(
                """
                SELECT EXISTS (
                    SELECT 1
                    FROM pg_roles
                    WHERE rolname = %s
                )
                """,
                (role,),
            ).fetchone()[0]

            if not exists:

                temporary_password = secrets.token_urlsafe(32)

                connection.execute(
                    sql.SQL(
                        "CREATE ROLE {} NOLOGIN PASSWORD {}"
                    ).format(
                        sql.Identifier(role),
                        sql.Literal(temporary_password),
                    )
                )

                print(f"Created role: {role}")

            else:

                print(f"Role already exists: {role}")

        connection.execute(
            """
            REVOKE ALL ON DATABASE
                customer_retention_demo
            FROM PUBLIC
            """
        )

        connection.execute(
            """
            GRANT CONNECT, CREATE
            ON DATABASE customer_retention_demo
            TO retention_owner
            """
        )

        connection.execute(
            """
            GRANT CONNECT
            ON DATABASE customer_retention_demo
            TO retention_app
            """
        )

    print("PASS: Cloud database roles configured.")


def enable_role_logins(host, admin_password):

    with connect(
        host,
        ADMIN_ROLE,
        admin_password,
    ) as connection:

        connection.execute(
            "ALTER ROLE retention_owner LOGIN"
        )

        connection.execute(
            "ALTER ROLE retention_app LOGIN"
        )


def initialize_schema(host, migration_password):

    with connect(
        host,
        MIGRATION_ROLE,
        migration_password,
    ) as connection:

        connection.execute(
            "CREATE SCHEMA IF NOT EXISTS retention"
        )

        connection.execute(
            """
            GRANT USAGE ON SCHEMA retention
            TO retention_app
            """
        )

    print("PASS: Retention schema configured.")


def apply_migrations(host, migration_password):

    os.environ.update({
        "DB_HOST": host,
        "DB_PORT": "5432",
        "DB_NAME": DATABASE,
        "DB_SCHEMA": "retention",
        "DB_MIGRATION_USER": MIGRATION_ROLE,
        "DB_MIGRATION_PASSWORD": migration_password,
        "PGSSLMODE": "require",
        "PGCHANNELBINDING": "require",
    })

    configuration = Config("alembic.ini")

    command.upgrade(configuration, "head")

    command.current(configuration)

    command.check(configuration)

    print("PASS: Cloud migration validation.")


def verify_database(
    host,
    migration_password,
    application_password,
):

    with connect(
        host,
        MIGRATION_ROLE,
        migration_password,
    ) as connection:

        tables = connection.execute(
            """
            SELECT table_name
            FROM information_schema.tables
            WHERE table_schema = 'retention'
            AND table_type = 'BASE TABLE'
            ORDER BY table_name
            """
        ).fetchall()

        print("\nCLOUD DATABASE TABLES")

        for table in tables:

            print(table[0])

        if len(tables) != 9:

            raise RuntimeError(
                "Unexpected number of database tables."
            )

        revision = connection.execute(
            """
            SELECT version_num
            FROM retention.alembic_version
            """
        ).fetchone()[0]

        print("\nMigration revision:", revision)

    with connect(
        host,
        APPLICATION_ROLE,
        application_password,
    ) as connection:

        permissions = connection.execute(
            """
            SELECT
                has_table_privilege(
                    current_user,
                    'retention.customers',
                    'SELECT'
                ),
                has_table_privilege(
                    current_user,
                    'retention.customers',
                    'INSERT'
                ),
                has_table_privilege(
                    current_user,
                    'retention.customers',
                    'DELETE'
                ),
                has_schema_privilege(
                    current_user,
                    'retention',
                    'CREATE'
                ),
                has_table_privilege(
                    current_user,
                    'retention.alembic_version',
                    'SELECT'
                )
            """
        ).fetchone()

        expected = (
            True,
            True,
            False,
            False,
            False,
        )

        if permissions != expected:

            raise RuntimeError(
                f"Unexpected permissions: {permissions}"
            )

    print("PASS: Application connection.")

    print("PASS: Application permissions.")

    print("PASS: Migration history protected.")


def main():

    print("NEON DEMONSTRATION DATABASE SETUP\n")

    host = input("Neon hostname: ").strip()

    if (
        not host.lower().endswith(".neon.tech")
        or "-pooler" in host
    ):

        raise ValueError(
            "A direct Neon database hostname is required."
        )

    admin_password = getpass(
        "Neon administrator password: "
    )

    create_roles(host, admin_password)

    print(
        "\nOpen the Neon Console and reset the passwords "
        "for retention_owner and retention_app."
    )

    input(
        "Press Enter after resetting both passwords..."
    )

    migration_password = getpass(
        "New retention_owner password: "
    )

    application_password = getpass(
        "New retention_app password: "
    )

    enable_role_logins(
        host,
        admin_password,
    )

    initialize_schema(
        host,
        migration_password,
    )

    apply_migrations(
        host,
        migration_password,
    )

    verify_database(
        host,
        migration_password,
        application_password,
    )

    print("\nALL CLOUD DATABASE CHECKS PASSED")


if __name__ == "__main__":

    main()