"""MLflow model registry and model promotion utilities."""

from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from src.tracking_config import (
    REGISTERED_MODEL_NAME,
    CANDIDATE_ALIAS,
    CHAMPION_ALIAS,
)

#Create or retrieve the registered model

def get_or_create_registered_model(
    client: MlflowClient,
    model_name: str = REGISTERED_MODEL_NAME,
):
    """Retrieve or create a registered model."""

    try:
        return client.get_registered_model(
            model_name
        )

    except MlflowException as error:

        if error.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise

    return client.create_registered_model(
        name=model_name,
        description=(
            "Customer churn prediction model for the "
            "Customer Retention Intelligence Platform."
        ),
    )


# Register the packaged production model

def register_production_model(
    client: MlflowClient,
    model_uri: str,
    run_id: str,
    application_version: str,
    model_checksum: str,
    model_name: str = REGISTERED_MODEL_NAME,
):
    """Register a validated packaged model."""

    run = client.get_run(run_id)

    if run.info.status != "FINISHED":

        raise ValueError(
            "Production run is not finished."
        )

    if run.data.tags.get(
        "packaging_validation"
    ) != "passed":

        raise ValueError(
            "Model packaging validation has not passed."
        )

    if run.data.tags.get(
        "packaged_model_uri"
    ) != model_uri:

        raise ValueError(
            "Packaged model URI mismatch."
        )

    if run.data.tags.get(
        "model_sha256"
    ) != model_checksum:

        raise ValueError(
            "Production model checksum mismatch."
        )

    if run.data.tags.get(
        "application_model_version"
    ) != application_version:

        raise ValueError(
            "Application model version mismatch."
        )

    get_or_create_registered_model(
        client,
        model_name,
    )

    versions = client.search_model_versions(
        f"name = '{model_name}'"
    )

    for model_version in versions:

        tags = model_version.tags

        if (
            tags.get("packaged_model_uri")
            == model_uri

            and tags.get("model_sha256")
            == model_checksum

            and tags.get("application_model_version")
            == application_version

            and model_version.run_id == run_id
        ):

            return model_version, "reused"

    model_id = None

    if model_uri.startswith("models:/m-"):
        model_id = model_uri.removeprefix("models:/")

    model_version = client.create_model_version(

        name=model_name,

        source=model_uri,

        run_id=run_id,

        model_id=model_id,

        tags={

            "application_model_version":
                application_version,

            "model_sha256":
                model_checksum,

            "packaged_model_uri":
                model_uri,

            "packaging_validation":
                "passed",

            "prediction_parity":
                "exact",

            "promotion_status":
                "pending",
        },

        description=(
            "Calibrated customer churn prediction model "
            "with validated production inference behaviour."
        ),

        await_creation_for=300,
    )

    return model_version, "created"


# assign the candidate alias

def assign_candidate_alias(
    client: MlflowClient,
    model_version: str,
    model_name: str = REGISTERED_MODEL_NAME,
):
    """Assign a validated model version as candidate."""

    version = client.get_model_version(
        model_name,
        str(model_version),
    )

    if version.status != "READY":

        raise ValueError(
            "Model version is not ready."
        )

    if version.tags.get(
        "packaging_validation"
    ) != "passed":

        raise ValueError(
            "Packaging validation is required."
        )

    client.set_registered_model_alias(

        name=model_name,

        alias=CANDIDATE_ALIAS,

        version=str(model_version),
    )

    return client.get_model_version_by_alias(

        name=model_name,

        alias=CANDIDATE_ALIAS,
    )


# Retrive a model by alias

def get_model_alias_uri(
    alias: str,
    model_name: str = REGISTERED_MODEL_NAME,
) -> str:
    """Construct a registered model alias URI."""

    if alias not in (
        CANDIDATE_ALIAS,
        CHAMPION_ALIAS,
    ):

        raise ValueError(
            f"Unsupported model alias: {alias}"
        )

    return f"models:/{model_name}@{alias}"

def promote_candidate_to_champion(
    client: MlflowClient,
    expected_version: str,
    approved: bool = False,
    model_name: str = REGISTERED_MODEL_NAME,
):
    """Promote a validated candidate to champion."""

    if approved is not True:

        raise ValueError(
            "Explicit promotion approval is required."
        )

    candidate = client.get_model_version_by_alias(

        name=model_name,

        alias=CANDIDATE_ALIAS,
    )

    if str(candidate.version) != str(expected_version):

        raise ValueError(
            "Candidate version does not match "
            "the approved version."
        )

    if candidate.status != "READY":

        raise ValueError(
            "Candidate model is not ready."
        )

    required_validations = {

        "packaging_validation": "passed",

        "registry_prediction_parity": "exact",

        "explainability_validation": "passed",

        "independent_environment_validation": "passed",
    }

    for tag_name, expected_value in (
        required_validations.items()
    ):

        actual_value = candidate.tags.get(
            tag_name
        )

        if actual_value != expected_value:

            raise ValueError(
                f"Promotion blocked: {tag_name} "
                f"must be {expected_value}."
            )

    production_run = client.get_run(
        candidate.run_id
    )

    if production_run.info.status != "FINISHED":

        raise ValueError(
            "Associated production run is not finished."
        )

    if not candidate.tags.get("model_sha256"):

        raise ValueError(
            "Candidate model checksum is missing."
        )

    if (
        candidate.tags["model_sha256"]
        != production_run.data.tags.get("model_sha256")
    ):

        raise ValueError(
            "Candidate model checksum mismatch."
        )

    if (
        production_run.data.tags.get(
            "independent_environment_validation"
        )
        != "passed"
    ):

        raise ValueError(
            "Independent validation evidence is missing."
        )

    client.set_registered_model_alias(

        name=model_name,

        alias=CHAMPION_ALIAS,

        version=str(candidate.version),
    )

    client.set_model_version_tag(

        name=model_name,

        version=str(candidate.version),

        key="promotion_status",

        value="approved",
    )

    return client.get_model_version_by_alias(

        name=model_name,

        alias=CHAMPION_ALIAS,
    )