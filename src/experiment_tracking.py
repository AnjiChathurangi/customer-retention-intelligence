"""Reusable utilities for MLflow experiment tracking."""

import hashlib
import json
import math

from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Mapping

from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from src.tracking_config import (
    get_experiment_name,
    get_tracking_uri,
)


def get_tracking_client(
    tracking_uri: str | None = None,
) -> MlflowClient:
    """Create an MLflow tracking client."""

    return MlflowClient(
        tracking_uri=tracking_uri or get_tracking_uri()
    )


def get_or_create_experiment(
    client: MlflowClient,
    experiment_key: str,
) -> str:
    """Retrieve or create a configured experiment."""

    experiment_name = get_experiment_name(
        experiment_key
    )

    experiment = client.get_experiment_by_name(
        experiment_name
    )

    if experiment is not None:

        if experiment.lifecycle_stage != "active":
            raise ValueError(
                f"Experiment is not active: "
                f"{experiment_name}"
            )

        return experiment.experiment_id

    try:
        return client.create_experiment(
            name=experiment_name
        )

    except MlflowException:
        # Handle a possible concurrent creation.
        experiment = client.get_experiment_by_name(
            experiment_name
        )

        if (
            experiment is not None
            and experiment.lifecycle_stage == "active"
        ):
            return experiment.experiment_id

        raise


@contextmanager
def tracked_run(
    client: MlflowClient,
    experiment_id: str,
    run_name: str,
    tags: Mapping[str, str] | None = None,
) -> Iterator[str]:
    """Create a run and manage its lifecycle."""

    run = client.create_run(
        experiment_id=experiment_id,
        run_name=run_name,
        tags=dict(tags or {}),
    )

    run_id = run.info.run_id

    try:
        yield run_id

    except KeyboardInterrupt:
        client.set_terminated(
            run_id,
            status="KILLED",
        )
        raise

    except Exception:
        client.set_terminated(
            run_id,
            status="FAILED",
        )
        raise

    else:
        client.set_terminated(
            run_id,
            status="FINISHED",
        )


def log_parameters(
    client: MlflowClient,
    run_id: str,
    parameters: Mapping[str, Any],
) -> None:
    """Log model and experiment parameters."""

    for key, value in parameters.items():

        if value is None:
            continue

        if isinstance(value, (dict, list, tuple)):
            value = json.dumps(
                value,
                sort_keys=True,
                default=str,
            )

        client.log_param(
            run_id,
            str(key),
            str(value),
        )


def log_metrics(
    client: MlflowClient,
    run_id: str,
    metrics: Mapping[str, Any],
    step: int = 0,
) -> None:
    """Validate and log finite numerical metrics."""

    validated_metrics = {}

    for key, value in metrics.items():

        if value is None or isinstance(value, bool):
            raise ValueError(
                f"Invalid metric value: {key}={value}"
            )

        try:
            numeric_value = float(value)

        except (TypeError, ValueError) as error:
            raise ValueError(
                f"Metric must be numerical: {key}"
            ) from error

        if not math.isfinite(numeric_value):
            raise ValueError(
                f"Metric must be finite: {key}"
            )

        validated_metrics[str(key)] = numeric_value

    for key, value in validated_metrics.items():

        client.log_metric(
            run_id=run_id,
            key=key,
            value=value,
            step=step,
        )


def log_tags(
    client: MlflowClient,
    run_id: str,
    tags: Mapping[str, Any],
) -> None:
    """Log descriptive run metadata."""

    for key, value in tags.items():

        if value is not None:
            client.set_tag(
                run_id,
                str(key),
                str(value),
            )


def log_report_artifact(
    client: MlflowClient,
    run_id: str,
    file_path: str | Path,
    artifact_path: str = "reports",
) -> None:
    """Log an existing report or artifact file."""

    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Artifact does not exist: {path}"
        )

    client.log_artifact(
        run_id=run_id,
        local_path=str(path),
        artifact_path=artifact_path,
    )


def log_configuration(
    client: MlflowClient,
    run_id: str,
    configuration: Mapping[str, Any],
    artifact_file: str = "configuration/config.json",
) -> None:
    """Log a configuration as a JSON artifact."""

    client.log_dict(
        run_id=run_id,
        dictionary=dict(configuration),
        artifact_file=artifact_file,
    )


def calculate_file_sha256(
    file_path: str | Path,
) -> str:
    """Calculate a SHA-256 checksum for a file."""

    digest = hashlib.sha256()

    with Path(file_path).open("rb") as file:

        for chunk in iter(
            lambda: file.read(65536),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def build_import_id(
    payload: Mapping[str, Any],
) -> str:
    """Generate a deterministic historical import ID."""

    serialized = json.dumps(
        dict(payload),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )

    return hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()


def find_existing_import(
    client: MlflowClient,
    experiment_id: str,
    import_id: str,
) -> str | None:
    """Find a previously completed historical import."""

    if (
        len(import_id) != 64
        or any(
            char not in "0123456789abcdef"
            for char in import_id
        )
    ):
        raise ValueError("Invalid historical import ID.")

    runs = client.search_runs(
        experiment_ids=[experiment_id],
        filter_string=(
            f"tags.import_id = '{import_id}' "
            "AND attributes.status = 'FINISHED'"
        ),
        max_results=1,
    )

    if runs:
        return runs[0].info.run_id

    return None


def retrieve_experiment_runs(
    client: MlflowClient,
    experiment_key: str,
):
    """Retrieve all runs from a configured experiment."""

    experiment_name = get_experiment_name(
        experiment_key
    )

    experiment = client.get_experiment_by_name(
        experiment_name
    )

    if experiment is None:
        return []

    runs = []
    page_token = None

    while True:

        page = client.search_runs(
            experiment_ids=[
                experiment.experiment_id
            ],
            max_results=1000,
            page_token=page_token,
        )

        runs.extend(page)

        page_token = page.token

        if not page_token:
            break

    return runs