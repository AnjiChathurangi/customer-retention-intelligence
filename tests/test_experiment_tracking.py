"""Tests for reusable MLflow tracking utilities."""

import pytest

from mlflow import MlflowClient

from src.tracking_config import (
    get_tracking_uri,
    get_experiment_name,
)

from src.experiment_tracking import (
    get_tracking_client,
    get_or_create_experiment,
    tracked_run,
    log_parameters,
    log_metrics,
    log_tags,
    log_configuration,
    log_report_artifact,
    build_import_id,
    find_existing_import,
    calculate_file_sha256,
    retrieve_experiment_runs,
)


@pytest.fixture(scope="module")
def tracking_client(tmp_path_factory):
    """Create an isolated SQLite tracking store."""

    storage = tmp_path_factory.mktemp(
        "mlflow_tracking"
    )

    database_path = (
        storage / "tracking.db"
    ).as_posix()

    tracking_uri = (
        f"sqlite:///{database_path}"
    )

    return MlflowClient(
        tracking_uri=tracking_uri
    )


@pytest.fixture
def experiment_id(
    tracking_client,
    tmp_path,
):
    """Create an isolated experiment."""

    artifact_dir = tmp_path / "artifacts"

    artifact_dir.mkdir()

    return tracking_client.create_experiment(
        name=f"test-{tmp_path.name}",
        artifact_location=artifact_dir.as_uri(),
    )


def test_default_tracking_uri(monkeypatch):

    monkeypatch.delenv(
        "MLFLOW_TRACKING_URI",
        raising=False,
    )

    assert get_tracking_uri() == (
        "http://127.0.0.1:5000"
    )


def test_tracking_uri_override(monkeypatch):

    monkeypatch.setenv(
        "MLFLOW_TRACKING_URI",
        "http://localhost:5001",
    )

    assert get_tracking_uri() == (
        "http://localhost:5001"
    )


def test_valid_experiment_name():

    assert get_experiment_name(
        "baseline"
    ) == "customer-churn-baseline"


def test_invalid_experiment_name():

    with pytest.raises(ValueError):

        get_experiment_name("unknown")


def test_client_creation():

    client = get_tracking_client(
        "http://127.0.0.1:5000"
    )

    assert isinstance(
        client,
        MlflowClient,
    )


def test_experiment_creation(
    tracking_client,
    tmp_path,
    monkeypatch,
):

    artifact_dir = tmp_path / "artifacts"

    original_create = (
        tracking_client.create_experiment
    )

    def create_with_local_artifacts(name):

        return original_create(
            name=name,
            artifact_location=artifact_dir.as_uri(),
        )

    monkeypatch.setattr(
        tracking_client,
        "create_experiment",
        create_with_local_artifacts,
    )

    first_id = get_or_create_experiment(
        tracking_client,
        "baseline",
    )

    second_id = get_or_create_experiment(
        tracking_client,
        "baseline",
    )

    assert first_id == second_id


def test_successful_run(
    tracking_client,
    experiment_id,
):

    with tracked_run(
        tracking_client,
        experiment_id,
        "successful-run",
    ) as run_id:

        assert tracking_client.get_run(
            run_id
        ).info.status == "RUNNING"

    assert tracking_client.get_run(
        run_id
    ).info.status == "FINISHED"


def test_failed_run(
    tracking_client,
    experiment_id,
):

    with pytest.raises(RuntimeError):

        with tracked_run(
            tracking_client,
            experiment_id,
            "failed-run",
        ) as run_id:

            raise RuntimeError(
                "Intentional test failure"
            )

    assert tracking_client.get_run(
        run_id
    ).info.status == "FAILED"


def test_parameter_logging(
    tracking_client,
    experiment_id,
):

    with tracked_run(
        tracking_client,
        experiment_id,
        "parameter-test",
    ) as run_id:

        log_parameters(
            tracking_client,
            run_id,
            {
                "random_state": 42,
                "feature_set": "enhanced",
                "missing_parameter": None,
            },
        )

    parameters = tracking_client.get_run(
        run_id
    ).data.params

    assert parameters["random_state"] == "42"

    assert parameters["feature_set"] == "enhanced"

    assert "missing_parameter" not in parameters


def test_metric_logging(
    tracking_client,
    experiment_id,
):

    with tracked_run(
        tracking_client,
        experiment_id,
        "metric-test",
    ) as run_id:

        log_metrics(
            tracking_client,
            run_id,
            {
                "roc_auc": 0.85,
                "recall": 0.72,
            },
        )

    metrics = tracking_client.get_run(
        run_id
    ).data.metrics

    assert metrics["roc_auc"] == pytest.approx(0.85)

    assert metrics["recall"] == pytest.approx(0.72)


@pytest.mark.parametrize(
    "invalid_value",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        "invalid",
        None,
        True,
    ],
)
def test_invalid_metric(
    tracking_client,
    experiment_id,
    invalid_value,
):

    with tracked_run(
        tracking_client,
        experiment_id,
        "invalid-metric-test",
    ) as run_id:

        with pytest.raises(ValueError):

            log_metrics(
                tracking_client,
                run_id,
                {
                    "metric": invalid_value,
                },
            )


def test_tag_logging(
    tracking_client,
    experiment_id,
):

    with tracked_run(
        tracking_client,
        experiment_id,
        "tag-test",
    ) as run_id:

        log_tags(
            tracking_client,
            run_id,
            {
                "run_origin": "historical_import",
            },
        )

    tags = tracking_client.get_run(
        run_id
    ).data.tags

    assert tags["run_origin"] == (
        "historical_import"
    )


def test_configuration_logging(
    tracking_client,
    experiment_id,
):

    with tracked_run(
        tracking_client,
        experiment_id,
        "configuration-test",
    ) as run_id:

        log_configuration(
            tracking_client,
            run_id,
            {"random_state": 42},
        )

    artifacts = tracking_client.list_artifacts(
        run_id,
        path="configuration",
    )

    assert any(
        artifact.path
        == "configuration/config.json"
        for artifact in artifacts
    )


def test_report_artifact_logging(
    tracking_client,
    experiment_id,
    tmp_path,
):

    report = tmp_path / "report.csv"

    report.write_text(
        "metric,value\nrecall,0.72\n",
        encoding="utf-8",
    )

    with tracked_run(
        tracking_client,
        experiment_id,
        "artifact-test",
    ) as run_id:

        log_report_artifact(
            tracking_client,
            run_id,
            report,
        )

    artifacts = tracking_client.list_artifacts(
        run_id,
        path="reports",
    )

    assert any(
        artifact.path == "reports/report.csv"
        for artifact in artifacts
    )


def test_missing_artifact(
    tracking_client,
    experiment_id,
    tmp_path,
):

    with tracked_run(
        tracking_client,
        experiment_id,
        "missing-artifact-test",
    ) as run_id:

        with pytest.raises(FileNotFoundError):

            log_report_artifact(
                tracking_client,
                run_id,
                tmp_path / "missing.csv",
            )


def test_import_id_deterministic():

    first = build_import_id(
        {"model": "logistic", "seed": 42}
    )

    second = build_import_id(
        {"seed": 42, "model": "logistic"}
    )

    assert first == second


def test_import_id_changes():

    first = build_import_id(
        {"seed": 42}
    )

    second = build_import_id(
        {"seed": 43}
    )

    assert first != second


def test_existing_import(
    tracking_client,
    experiment_id,
):

    import_id = build_import_id(
        {"model": "gradient_boosting"}
    )

    assert find_existing_import(
        tracking_client,
        experiment_id,
        import_id,
    ) is None

    with tracked_run(
        tracking_client,
        experiment_id,
        "historical-test",
        tags={"import_id": import_id},
    ) as run_id:

        pass

    assert find_existing_import(
        tracking_client,
        experiment_id,
        import_id,
    ) == run_id


def test_failed_import_not_reused(
    tracking_client,
    experiment_id,
):

    import_id = build_import_id(
        {"model": "failed_model"}
    )

    with pytest.raises(RuntimeError):

        with tracked_run(
            tracking_client,
            experiment_id,
            "failed-import",
            tags={"import_id": import_id},
        ):

            raise RuntimeError("Test failure")

    assert find_existing_import(
        tracking_client,
        experiment_id,
        import_id,
    ) is None


def test_file_checksum(tmp_path):

    file = tmp_path / "sample.txt"

    file.write_bytes(b"abc")

    assert calculate_file_sha256(file) == (
        "ba7816bf8f01cfea414140de5dae2223"
        "b00361a396177a9cb410ff61f20015ad"
    )


def test_missing_experiment_retrieval(
    tracking_client,
):

    assert retrieve_experiment_runs(
        tracking_client,
        "production",
    ) == []