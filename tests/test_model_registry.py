"""Tests for MLflow model registry utilities."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from mlflow.protos.databricks_pb2 import (
    RESOURCE_DOES_NOT_EXIST,
    INTERNAL_ERROR,
)

from src.model_registry import (
    get_or_create_registered_model,
    register_production_model,
    assign_candidate_alias,
    get_model_alias_uri,
    promote_candidate_to_champion,
)

from src.tracking_config import (
    REGISTERED_MODEL_NAME,
    CANDIDATE_ALIAS,
    CHAMPION_ALIAS,
)


MODEL_URI = "models:/m-test-model"
RUN_ID = "test-production-run"
MODEL_VERSION = "1.0.0"
MODEL_CHECKSUM = "a" * 64


@pytest.fixture
def mock_client():

    client = Mock(spec=MlflowClient)

    client.get_run.return_value = SimpleNamespace(

        info=SimpleNamespace(
            status="FINISHED"
        ),

        data=SimpleNamespace(
            tags={
                "packaging_validation": "passed",
                "packaged_model_uri": MODEL_URI,
                "model_sha256": MODEL_CHECKSUM,
                "application_model_version": MODEL_VERSION,
            }
        ),
    )

    client.get_registered_model.return_value = (
        SimpleNamespace(
            name=REGISTERED_MODEL_NAME
        )
    )

    client.search_model_versions.return_value = []

    client.create_model_version.return_value = (
        SimpleNamespace(
            name=REGISTERED_MODEL_NAME,
            version="1",
            status="READY",
        )
    )

    return client


@pytest.fixture
def registration_arguments():

    return {
        "model_uri": MODEL_URI,
        "run_id": RUN_ID,
        "application_version": MODEL_VERSION,
        "model_checksum": MODEL_CHECKSUM,
    }


# Registered model creation tests

def test_existing_registered_model_reused(mock_client):

    result = get_or_create_registered_model(
        mock_client
    )

    assert result.name == REGISTERED_MODEL_NAME

    mock_client.create_registered_model.assert_not_called()


def test_missing_registered_model_created(mock_client):

    mock_client.get_registered_model.side_effect = (
        MlflowException(
            "Model does not exist",
            error_code=RESOURCE_DOES_NOT_EXIST,
        )
    )

    mock_client.create_registered_model.return_value = (
        SimpleNamespace(
            name=REGISTERED_MODEL_NAME
        )
    )

    result = get_or_create_registered_model(
        mock_client
    )

    assert result.name == REGISTERED_MODEL_NAME

    mock_client.create_registered_model.assert_called_once()

def test_unexpected_registry_error_propagated(mock_client):

    mock_client.get_registered_model.side_effect = (
        MlflowException(
            "Internal error",
            error_code=INTERNAL_ERROR,
        )
    )

    with pytest.raises(MlflowException):

        get_or_create_registered_model(
            mock_client
        )

    mock_client.create_registered_model.assert_not_called()

# Product registration tests
def test_valid_production_model_registered(
    mock_client,
    registration_arguments,
):

    version, status = register_production_model(
        mock_client,
        **registration_arguments,
    )

    assert version.version == "1"
    assert status == "created"

    mock_client.create_model_version.assert_called_once()


def test_unfinished_production_run_rejected(
    mock_client,
    registration_arguments,
):

    mock_client.get_run.return_value.info.status = (
        "RUNNING"
    )

    with pytest.raises(
        ValueError,
        match="not finished",
    ):

        register_production_model(
            mock_client,
            **registration_arguments,
        )

    mock_client.create_model_version.assert_not_called()


@pytest.mark.parametrize(
    "tag_name,invalid_value",
    [
        ("packaging_validation", "failed"),
        ("packaged_model_uri", "incorrect-uri"),
        ("model_sha256", "incorrect-checksum"),
        ("application_model_version", "2.0.0"),
    ],
)
def test_invalid_production_metadata_rejected(
    mock_client,
    registration_arguments,
    tag_name,
    invalid_value,
):

    mock_client.get_run.return_value.data.tags[
        tag_name
    ] = invalid_value

    with pytest.raises(ValueError):

        register_production_model(
            mock_client,
            **registration_arguments,
        )

    mock_client.create_model_version.assert_not_called()


def test_existing_model_version_reused(
    mock_client,
    registration_arguments,
):

    existing_version = SimpleNamespace(

        version="1",

        run_id=RUN_ID,

        tags={
            "packaged_model_uri": MODEL_URI,
            "model_sha256": MODEL_CHECKSUM,
            "application_model_version": MODEL_VERSION,
        },
    )

    mock_client.search_model_versions.return_value = [
        existing_version
    ]

    version, status = register_production_model(
        mock_client,
        **registration_arguments,
    )

    assert version.version == "1"
    assert status == "reused"

    mock_client.create_model_version.assert_not_called()


# Candidate alias tests

def test_candidate_alias_assigned(mock_client):

    version = SimpleNamespace(
        version="1",
        status="READY",
        tags={
            "packaging_validation": "passed"
        },
    )

    mock_client.get_model_version.return_value = version

    mock_client.get_model_version_by_alias.return_value = (
        version
    )

    result = assign_candidate_alias(
        mock_client,
        "1",
    )

    assert result.version == "1"

    mock_client.set_registered_model_alias.assert_called_once_with(
        name=REGISTERED_MODEL_NAME,
        alias=CANDIDATE_ALIAS,
        version="1",
    )


def test_candidate_not_ready_rejected(mock_client):

    mock_client.get_model_version.return_value = (
        SimpleNamespace(
            status="PENDING_REGISTRATION",
            tags={
                "packaging_validation": "passed"
            },
        )
    )

    with pytest.raises(
        ValueError,
        match="not ready",
    ):

        assign_candidate_alias(
            mock_client,
            "1",
        )

    mock_client.set_registered_model_alias.assert_not_called()


def test_unvalidated_candidate_rejected(mock_client):

    mock_client.get_model_version.return_value = (
        SimpleNamespace(
            status="READY",
            tags={
                "packaging_validation": "failed"
            },
        )
    )

    with pytest.raises(
        ValueError,
        match="Packaging validation",
    ):

        assign_candidate_alias(
            mock_client,
            "1",
        )

    mock_client.set_registered_model_alias.assert_not_called()



# Alias URI tests

@pytest.mark.parametrize(
    "alias",
    [
        CANDIDATE_ALIAS,
        CHAMPION_ALIAS,
    ],
)
def test_valid_alias_uri(alias):

    result = get_model_alias_uri(alias)

    assert result == (
        f"models:/{REGISTERED_MODEL_NAME}@{alias}"
    )


def test_invalid_alias_rejected():

    with pytest.raises(
        ValueError,
        match="Unsupported model alias",
    ):

        get_model_alias_uri("unknown")


# Isolated registry integration test

def test_registered_model_sqlite_integration(tmp_path):

    database_path = (
        tmp_path / "registry.db"
    ).as_posix()

    isolated_uri = (
        f"sqlite:///{database_path}"
    )

    client = MlflowClient(
        tracking_uri=isolated_uri,
        registry_uri=isolated_uri,
    )

    first_model = get_or_create_registered_model(
        client
    )

    second_model = get_or_create_registered_model(
        client
    )

    assert first_model.name == REGISTERED_MODEL_NAME

    assert second_model.name == first_model.name

    models = client.search_registered_models()

    assert len(models) == 1


@pytest.fixture
def validated_candidate(mock_client):

    candidate = SimpleNamespace(

        version="1",

        status="READY",

        run_id=RUN_ID,

        tags={

            "packaging_validation": "passed",

            "registry_prediction_parity": "exact",

            "explainability_validation": "passed",

            "independent_environment_validation": "passed",

            "model_sha256": MODEL_CHECKSUM,
        },
    )

    mock_client.get_model_version_by_alias.return_value = (
        candidate
    )

    mock_client.get_run.return_value.data.tags[
        "independent_environment_validation"
    ] = "passed"

    return candidate


def test_valid_candidate_promoted(
    mock_client,
    validated_candidate,
):

    result = promote_candidate_to_champion(

        client=mock_client,

        expected_version="1",

        approved=True,
    )

    assert result.version == "1"

    mock_client.set_registered_model_alias.assert_called_once_with(

        name=REGISTERED_MODEL_NAME,

        alias=CHAMPION_ALIAS,

        version="1",
    )

    mock_client.set_model_version_tag.assert_called_once_with(

        name=REGISTERED_MODEL_NAME,

        version="1",

        key="promotion_status",

        value="approved",
    )


def test_promotion_without_approval_rejected(
    mock_client,
    validated_candidate,
):

    with pytest.raises(
        ValueError,
        match="Explicit promotion approval",
    ):

        promote_candidate_to_champion(

            client=mock_client,

            expected_version="1",
        )

    mock_client.set_registered_model_alias.assert_not_called()


def test_incorrect_candidate_version_rejected(
    mock_client,
    validated_candidate,
):

    with pytest.raises(
        ValueError,
        match="Candidate version does not match",
    ):

        promote_candidate_to_champion(

            client=mock_client,

            expected_version="2",

            approved=True,
        )

    mock_client.set_registered_model_alias.assert_not_called()


def test_unready_candidate_promotion_rejected(
    mock_client,
    validated_candidate,
):

    validated_candidate.status = (
        "PENDING_REGISTRATION"
    )

    with pytest.raises(
        ValueError,
        match="not ready",
    ):

        promote_candidate_to_champion(

            client=mock_client,

            expected_version="1",

            approved=True,
        )

    mock_client.set_registered_model_alias.assert_not_called()


@pytest.mark.parametrize(
    "validation_tag",
    [
        "packaging_validation",
        "registry_prediction_parity",
        "explainability_validation",
        "independent_environment_validation",
    ],
)
def test_failed_validation_blocks_promotion(
    mock_client,
    validated_candidate,
    validation_tag,
):

    validated_candidate.tags[
        validation_tag
    ] = "failed"

    with pytest.raises(
        ValueError,
        match="Promotion blocked",
    ):

        promote_candidate_to_champion(

            client=mock_client,

            expected_version="1",

            approved=True,
        )

    mock_client.set_registered_model_alias.assert_not_called()


def test_missing_validation_blocks_promotion(
    mock_client,
    validated_candidate,
):

    validated_candidate.tags.pop(
        "independent_environment_validation"
    )

    with pytest.raises(
        ValueError,
        match="Promotion blocked",
    ):

        promote_candidate_to_champion(

            client=mock_client,

            expected_version="1",

            approved=True,
        )

    mock_client.set_registered_model_alias.assert_not_called()


def test_checksum_mismatch_blocks_promotion(
    mock_client,
    validated_candidate,
):

    validated_candidate.tags[
        "model_sha256"
    ] = "b" * 64

    with pytest.raises(
        ValueError,
        match="checksum mismatch",
    ):

        promote_candidate_to_champion(

            client=mock_client,

            expected_version="1",

            approved=True,
        )

    mock_client.set_registered_model_alias.assert_not_called()


def test_unfinished_run_blocks_promotion(
    mock_client,
    validated_candidate,
):

    mock_client.get_run.return_value.info.status = (
        "RUNNING"
    )

    with pytest.raises(
        ValueError,
        match="not finished",
    ):

        promote_candidate_to_champion(

            client=mock_client,

            expected_version="1",

            approved=True,
        )

    mock_client.set_registered_model_alias.assert_not_called()


def test_missing_run_validation_blocks_promotion(
    mock_client,
    validated_candidate,
):

    mock_client.get_run.return_value.data.tags.pop(
        "independent_environment_validation"
    )

    with pytest.raises(
        ValueError,
        match="validation evidence is missing",
    ):

        promote_candidate_to_champion(

            client=mock_client,

            expected_version="1",

            approved=True,
        )

    mock_client.set_registered_model_alias.assert_not_called()