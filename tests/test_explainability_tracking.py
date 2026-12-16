"""Tests for MLflow explainability artifact integration."""

import json

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from mlflow import MlflowClient

from src.explainability_tracking import (
    EXPLAINABILITY_ARTIFACT_FILES,
    build_explainability_manifest,
    log_explainability_artifacts,
)

from src.experiment_tracking import (
    calculate_file_sha256,
    build_import_id,
)


MODEL_CHECKSUM = "a" * 64
RUN_ID = "test-production-run"


@pytest.fixture
def explainability_reports(tmp_path):

    for filename in EXPLAINABILITY_ARTIFACT_FILES:

        path = tmp_path / filename

        if filename.endswith(".json"):

            path.write_text(
                json.dumps({
                    "method": "SHAP"
                }),
                encoding="utf-8",
            )

        else:

            path.write_text(
                "feature,importance\n"
                "Contract,0.5\n",
                encoding="utf-8",
            )

    return tmp_path


@pytest.fixture
def mock_client():

    client = Mock(spec=MlflowClient)

    client.get_run.return_value = SimpleNamespace(

        info=SimpleNamespace(
            status="FINISHED"
        ),

        data=SimpleNamespace(
            tags={
                "model_sha256": MODEL_CHECKSUM
            }
        ),
    )

    return client


# Manifest tests

def test_manifest_contains_all_artifacts(
    explainability_reports,
):

    manifest = build_explainability_manifest(
        MODEL_CHECKSUM,
        explainability_reports,
    )

    assert set(manifest["artifacts"]) == set(
        EXPLAINABILITY_ARTIFACT_FILES
    )

    assert len(manifest["artifacts"]) == 7


def test_manifest_model_association(
    explainability_reports,
):

    manifest = build_explainability_manifest(
        MODEL_CHECKSUM,
        explainability_reports,
    )

    assert (
        manifest["associated_model_sha256"]
        == MODEL_CHECKSUM
    )

    assert manifest["explanation_method"] == "SHAP"

    assert (
        manifest["artifact_scope"]
        == "aggregate_reports"
    )


def test_manifest_checksums_correct(
    explainability_reports,
):

    manifest = build_explainability_manifest(
        MODEL_CHECKSUM,
        explainability_reports,
    )

    for filename, details in manifest["artifacts"].items():

        path = explainability_reports / filename

        assert details["sha256"] == (
            calculate_file_sha256(path)
        )

        assert details["size_bytes"] == (
            path.stat().st_size
        )


def test_missing_artifact_rejected(
    explainability_reports,
):

    path = (
        explainability_reports
        / EXPLAINABILITY_ARTIFACT_FILES[0]
    )

    path.unlink()

    with pytest.raises(FileNotFoundError):

        build_explainability_manifest(
            MODEL_CHECKSUM,
            explainability_reports,
        )


def test_empty_artifact_rejected(
    explainability_reports,
):

    path = (
        explainability_reports
        / EXPLAINABILITY_ARTIFACT_FILES[0]
    )

    path.write_text(
        "",
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="Empty explainability artifact",
    ):

        build_explainability_manifest(
            MODEL_CHECKSUM,
            explainability_reports,
        )


def test_manifest_id_deterministic(
    explainability_reports,
):

    first = build_explainability_manifest(
        MODEL_CHECKSUM,
        explainability_reports,
    )

    second = build_explainability_manifest(
        MODEL_CHECKSUM,
        explainability_reports,
    )

    assert build_import_id(first) == (
        build_import_id(second)
    )


def test_changed_artifact_changes_manifest(
    explainability_reports,
):

    first = build_explainability_manifest(
        MODEL_CHECKSUM,
        explainability_reports,
    )

    path = (
        explainability_reports
        / "grouped_shap_importance.csv"
    )

    path.write_text(
        "feature,importance\nContract,0.9\n",
        encoding="utf-8",
    )

    second = build_explainability_manifest(
        MODEL_CHECKSUM,
        explainability_reports,
    )

    assert build_import_id(first) != (
        build_import_id(second)
    )


# explainability logging tests

def test_explainability_artifacts_logged(
    mock_client,
    explainability_reports,
):

    result = log_explainability_artifacts(

        client=mock_client,

        run_id=RUN_ID,

        model_checksum=MODEL_CHECKSUM,

        reports_dir=explainability_reports,
    )

    assert result["status"] == "created"

    assert mock_client.log_artifact.call_count == 7

    mock_client.log_dict.assert_called_once()

    assert mock_client.set_tag.call_count == 3


def test_existing_explainability_manifest_reused(
    mock_client,
    explainability_reports,
):

    manifest = build_explainability_manifest(
        MODEL_CHECKSUM,
        explainability_reports,
    )

    manifest_id = build_import_id(manifest)

    mock_client.get_run.return_value.data.tags[
        "explainability_manifest_id"
    ] = manifest_id

    result = log_explainability_artifacts(

        client=mock_client,

        run_id=RUN_ID,

        model_checksum=MODEL_CHECKSUM,

        reports_dir=explainability_reports,
    )

    assert result["status"] == "reused"

    assert result["manifest_id"] == manifest_id

    mock_client.log_artifact.assert_not_called()

    mock_client.log_dict.assert_not_called()


def test_changed_existing_manifest_rejected(
    mock_client,
    explainability_reports,
):

    mock_client.get_run.return_value.data.tags[
        "explainability_manifest_id"
    ] = "previous-manifest-id"

    with pytest.raises(
        ValueError,
        match="artifacts have changed",
    ):

        log_explainability_artifacts(

            client=mock_client,

            run_id=RUN_ID,

            model_checksum=MODEL_CHECKSUM,

            reports_dir=explainability_reports,
        )

    mock_client.log_artifact.assert_not_called()


def test_unfinished_production_run_rejected(
    mock_client,
    explainability_reports,
):

    mock_client.get_run.return_value.info.status = (
        "RUNNING"
    )

    with pytest.raises(
        ValueError,
        match="must be finished",
    ):

        log_explainability_artifacts(

            client=mock_client,

            run_id=RUN_ID,

            model_checksum=MODEL_CHECKSUM,

            reports_dir=explainability_reports,
        )

    mock_client.log_artifact.assert_not_called()


def test_model_checksum_mismatch_rejected(
    mock_client,
    explainability_reports,
):

    with pytest.raises(
        ValueError,
        match="checksum mismatch",
    ):

        log_explainability_artifacts(

            client=mock_client,

            run_id=RUN_ID,

            model_checksum="b" * 64,

            reports_dir=explainability_reports,
        )

    mock_client.log_artifact.assert_not_called()


# Artifact upload failure test

def test_artifact_failure_does_not_mark_complete(
    mock_client,
    explainability_reports,
):

    mock_client.log_artifact.side_effect = (
        RuntimeError("Artifact upload failed")
    )

    with pytest.raises(
        RuntimeError,
        match="Artifact upload failed",
    ):

        log_explainability_artifacts(

            client=mock_client,

            run_id=RUN_ID,

            model_checksum=MODEL_CHECKSUM,

            reports_dir=explainability_reports,
        )

    mock_client.set_tag.assert_not_called()


