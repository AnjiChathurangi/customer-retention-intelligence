"""MLflow integration for production explainability."""

from pathlib import Path

from mlflow import MlflowClient

from src.model_config import (
    EXPLAINABILITY_REPORTS_DIR,
)

from src.experiment_tracking import (
    calculate_file_sha256,
    build_import_id,
    log_report_artifact,
    log_configuration,
)


EXPLAINABILITY_ARTIFACT_FILES = (

    "explainability_metadata.json",

    "global_shap_importance.csv",

    "grouped_shap_importance.csv",

    "builtin_feature_importance.csv",

    "feature_importance_comparison.csv",

    "feature_type_summary.csv",

    "feature_group_mapping.csv",
)

# Validate explainability artifacts

def build_explainability_manifest(
    model_checksum: str,
    reports_dir: Path = EXPLAINABILITY_REPORTS_DIR,
) -> dict:
    """Build an integrity manifest for SHAP reports."""

    reports_dir = Path(reports_dir)

    artifacts = {}

    for filename in EXPLAINABILITY_ARTIFACT_FILES:

        path = reports_dir / filename

        if not path.is_file():

            raise FileNotFoundError(
                f"Missing explainability artifact: {path}"
            )

        if path.stat().st_size == 0:

            raise ValueError(
                f"Empty explainability artifact: {path}"
            )

        artifacts[filename] = {

            "sha256":
                calculate_file_sha256(path),

            "size_bytes":
                path.stat().st_size,
        }

    manifest = {

        "schema_version": "1.0",

        "associated_model_sha256":
            model_checksum,

        "explanation_method":
            "SHAP",

        "artifact_scope":
            "aggregate_reports",

        "artifacts":
            artifacts,
    }

    return manifest

# log explainability artifacts

def log_explainability_artifacts(
    client: MlflowClient,
    run_id: str,
    model_checksum: str,
    reports_dir: Path = EXPLAINABILITY_REPORTS_DIR,
) -> dict:
    """Log existing explainability reports."""

    run = client.get_run(run_id)

    if run.info.status != "FINISHED":

        raise ValueError(
            "Production evaluation must be finished."
        )

    if run.data.tags.get(
        "model_sha256"
    ) != model_checksum:

        raise ValueError(
            "Production model checksum mismatch."
        )

    manifest = build_explainability_manifest(

        model_checksum=model_checksum,

        reports_dir=reports_dir,
    )

    manifest_id = build_import_id(
        manifest
    )

    existing_id = run.data.tags.get(
        "explainability_manifest_id"
    )

    if existing_id == manifest_id:

        return {

            "status": "reused",

            "manifest_id": manifest_id,

            "manifest": manifest,
        }

    if existing_id is not None:

        raise ValueError(
            "Explainability artifacts have changed. "
            "Review the changes before replacing them."
        )

    for filename in EXPLAINABILITY_ARTIFACT_FILES:

        log_report_artifact(

            client=client,

            run_id=run_id,

            file_path=(
                Path(reports_dir) / filename
            ),

            artifact_path="explainability/reports",
        )

    log_configuration(

        client,

        run_id,

        manifest,

        "explainability/manifest.json",
    )

    client.set_tag(

        run_id,

        "explainability_manifest_id",

        manifest_id,
    )

    client.set_tag(

        run_id,

        "explainability_artifacts_logged",

        "true",
    )

    client.set_tag(

        run_id,

        "explanation_method",

        "SHAP",
    )

    return {

        "status": "created",

        "manifest_id": manifest_id,

        "manifest": manifest,
    }



