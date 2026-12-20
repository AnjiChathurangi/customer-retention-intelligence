"""Tests for database configuration."""

import pytest

from src.database.config import (
    DatabaseSettings,
    load_database_settings,
)


@pytest.fixture
def valid_settings():

    return {

        "host": "127.0.0.1",

        "port": 5432,

        "database": "customer_retention_test",

        "schema": "retention",

        "username": "test_user",

        "password": "synthetic-test-password",
    }


def test_valid_database_settings(valid_settings):

    settings = DatabaseSettings(
        **valid_settings
    )

    assert settings.port == 5432

    assert settings.schema == "retention"


def test_password_hidden_in_representation(
    valid_settings,
):

    settings = DatabaseSettings(
        **valid_settings
    )

    assert settings.password not in repr(settings)


def test_database_url_creation(valid_settings):

    settings = DatabaseSettings(
        **valid_settings
    )

    url = settings.create_url()

    assert url.drivername == "postgresql+psycopg"

    assert url.username == "test_user"

    assert url.database == "customer_retention_test"


def test_special_characters_in_password(
    valid_settings,
):

    valid_settings["password"] = "test@pass:/#%"

    settings = DatabaseSettings(
        **valid_settings
    )

    url = settings.create_url()

    assert url.password == "test@pass:/#%"

    assert "test@pass:/#%" not in (
        url.render_as_string(hide_password=True)
    )


@pytest.mark.parametrize(
    "port",
    [0, -1, 65536, True, "5432"],
)
def test_invalid_database_port(
    valid_settings,
    port,
):

    valid_settings["port"] = port

    with pytest.raises(
        ValueError,
        match="Database port",
    ):

        DatabaseSettings(**valid_settings)


@pytest.mark.parametrize(
    "field_name",
    [
        "host",
        "database",
        "schema",
        "username",
        "password",
    ],
)
def test_missing_required_setting(
    valid_settings,
    field_name,
):

    valid_settings[field_name] = ""

    with pytest.raises(
        ValueError,
        match=field_name,
    ):

        DatabaseSettings(**valid_settings)


def test_invalid_schema_rejected(valid_settings):

    valid_settings["schema"] = "public"

    with pytest.raises(
        ValueError,
        match="Expected database schema",
    ):

        DatabaseSettings(**valid_settings)


def test_placeholder_password_rejected(
    valid_settings,
):

    valid_settings["password"] = (
        "replace_with_application_password"
    )

    with pytest.raises(
        ValueError,
        match="placeholder",
    ):

        DatabaseSettings(**valid_settings)


def test_invalid_database_role():

    with pytest.raises(
        ValueError,
        match="Unsupported database role",
    ):

        load_database_settings(
            role="invalid"
        )


@pytest.fixture
def isolated_environment(
    tmp_path,
    monkeypatch,
):

    keys = [

        "DB_HOST",
        "DB_PORT",
        "DB_NAME",
        "DB_SCHEMA",
        "DB_USER",
        "DB_PASSWORD",
        "DB_MIGRATION_USER",
        "DB_MIGRATION_PASSWORD",
    ]

    for key in keys:

        monkeypatch.delenv(
            key,
            raising=False,
        )

    env_file = tmp_path / ".env"

    env_file.write_text(

        "\n".join([

            "DB_HOST=127.0.0.1",

            "DB_PORT=5432",

            "DB_NAME=customer_retention_test",

            "DB_SCHEMA=retention",

            "DB_USER=test_app",

            "DB_PASSWORD=test-app-password",

            "DB_MIGRATION_USER=test_owner",

            "DB_MIGRATION_PASSWORD=test-owner-password",
        ]),

        encoding="utf-8",
    )

    return env_file


def test_load_application_settings(
    isolated_environment,
):

    settings = load_database_settings(

        role="application",

        env_path=isolated_environment,
    )

    assert settings.username == "test_app"

    assert settings.database == (
        "customer_retention_test"
    )


def test_load_migration_settings(
    isolated_environment,
):

    settings = load_database_settings(

        role="migration",

        env_path=isolated_environment,
    )

    assert settings.username == "test_owner"


def test_environment_variable_precedence(
    isolated_environment,
    monkeypatch,
):

    monkeypatch.setenv(
        "DB_PORT",
        "5433",
    )

    settings = load_database_settings(

        env_path=isolated_environment,
    )

    assert settings.port == 5433


def test_invalid_port_configuration(
    isolated_environment,
    monkeypatch,
):

    monkeypatch.setenv(
        "DB_PORT",
        "invalid",
    )

    with pytest.raises(
        ValueError,
        match="DB_PORT must be an integer",
    ):

        load_database_settings(

            env_path=isolated_environment,
        )