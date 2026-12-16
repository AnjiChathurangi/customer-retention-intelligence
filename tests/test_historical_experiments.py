"""Tests for historical MLflow experiment imports."""

import pandas as pd
import pytest

from mlflow import MlflowClient

from src.historical_experiments import (
    validate_required_columns,
    validate_unique_keys,
    get_matching_record,
    get_configuration_identity,
    extract_cv_metrics,
    extract_oof_metrics,
    extract_generalization_metrics,
    extract_business_metrics,
    build_configuration_mapping,
    get_configuration_label,
    import_historical_record,
)


@pytest.fixture
def sample_cv_record():

    return {
        "model": "logistic_regression",

        "feature_set": "enhanced",

        "imbalance_strategy": "none",

        "test_average_precision_mean": 0.66,

        "test_average_precision_std": 0.02,

        "train_average_precision_mean": 0.67,

        "test_roc_auc_mean": 0.85,

        "fit_time_mean": 0.1,
    }


@pytest.fixture
def sample_dataframe(sample_cv_record):

    return pd.DataFrame(
        [sample_cv_record]
    )


def test_required_columns_valid(
    sample_dataframe,
):

    validate_required_columns(
        sample_dataframe,
        ["model", "feature_set"],
        "test_report",
    )


def test_missing_required_column(
    sample_dataframe,
):

    with pytest.raises(ValueError):

        validate_required_columns(
            sample_dataframe,
            ["unknown_column"],
            "test_report",
        )


def test_unique_keys_valid(
    sample_dataframe,
):

    validate_unique_keys(
        sample_dataframe,
        ["model", "feature_set"],
        "test_report",
    )


def test_duplicate_keys_rejected(
    sample_dataframe,
):

    duplicated = pd.concat(
        [
            sample_dataframe,
            sample_dataframe,
        ],
        ignore_index=True,
    )

    with pytest.raises(ValueError):

        validate_unique_keys(
            duplicated,
            ["model", "feature_set"],
            "test_report",
        )


def test_missing_identity_rejected(
    sample_dataframe,
):

    sample_dataframe.loc[
        0, "model"
    ] = None

    with pytest.raises(ValueError):

        validate_unique_keys(
            sample_dataframe,
            ["model"],
            "test_report",
        )


def test_matching_record(
    sample_dataframe,
):

    record = get_matching_record(
        sample_dataframe,
        {"model": "logistic_regression"},
    )

    assert record["feature_set"] == "enhanced"


def test_optional_missing_record(
    sample_dataframe,
):

    assert get_matching_record(
        sample_dataframe,
        {"model": "unknown"},
    ) is None


def test_required_missing_record(
    sample_dataframe,
):

    with pytest.raises(ValueError):

        get_matching_record(
            sample_dataframe,
            {"model": "unknown"},
            required=True,
        )


def test_ambiguous_match(
    sample_dataframe,
):

    duplicated = pd.concat(
        [
            sample_dataframe,
            sample_dataframe,
        ],
        ignore_index=True,
    )

    with pytest.raises(ValueError):

        get_matching_record(
            duplicated,
            {"model": "logistic_regression"},
        )


def test_configuration_identity(
    sample_cv_record,
):

    identity = get_configuration_identity(
        sample_cv_record
    )

    assert identity == {
        "model": "logistic_regression",
        "feature_set": "enhanced",
        "imbalance_strategy": "none",
    }


def test_cv_metric_transformation(
    sample_cv_record,
):

    metrics = extract_cv_metrics(
        sample_cv_record
    )

    assert metrics[
        "cv_average_precision_mean"
    ] == pytest.approx(0.66)

    assert metrics[
        "cv_average_precision_std"
    ] == pytest.approx(0.02)

    assert metrics[
        "cv_train_average_precision_mean"
    ] == pytest.approx(0.67)

    assert metrics[
        "cv_fit_time_mean"
    ] == pytest.approx(0.1)


def test_missing_primary_metric():

    with pytest.raises(ValueError):

        extract_cv_metrics({
            "test_accuracy_mean": 0.8,
        })


def test_oof_metric_transformation():

    metrics = extract_oof_metrics({
        "accuracy": 0.8,

        "average_precision": 0.66,

        "true_positives": 800,

        "configuration": "example",
    })

    assert metrics == {
        "oof_accuracy": 0.8,

        "oof_average_precision": 0.66,

        "oof_true_positives": 800.0,
    }


def test_missing_oof_metrics():

    assert extract_oof_metrics(None) == {}


def test_generalization_metrics():

    metrics = extract_generalization_metrics({
        "accuracy_gap": 0.02,

        "average_precision_gap": 0.03,

        "model": "example",
    })

    assert metrics == {
        "generalization_accuracy_gap": 0.02,

        "generalization_average_precision_gap":
            0.03,
    }


def test_missing_generalization_metrics():

    assert extract_generalization_metrics(
        None
    ) == {}


def test_business_metrics():

    metrics = extract_business_metrics({
        "customers_flagged": 1000,

        "flagged_percentage": 20.0,

        "recall": 0.75,
    })

    assert metrics == {
        "business_customers_flagged": 1000.0,

        "business_flagged_percentage": 20.0,

        "business_recall": 0.75,
    }


def test_missing_business_metrics():

    assert extract_business_metrics(
        None
    ) == {}


def test_configuration_mapping(
    sample_cv_record,
):

    dataframe = pd.DataFrame([
        {
            **sample_cv_record,

            "configuration":
                "Logistic - Enhanced",
        }
    ])

    mapping = build_configuration_mapping(
        dataframe
    )

    assert mapping[
        (
            "logistic_regression",
            "enhanced",
            "none",
        )
    ] == "Logistic - Enhanced"


def test_existing_configuration_label():

    assert get_configuration_label(
        {"configuration": "XGBoost - Optimized"},
        {},
    ) == "XGBoost - Optimized"


def test_dummy_configuration_label():

    assert get_configuration_label(
        {
            "model": "dummy",
            "feature_set": "baseline",
            "imbalance_strategy": "none",
        },
        {},
    ) == "Dummy"


def test_configuration_fallback(
    sample_cv_record,
):

    assert get_configuration_label(
        sample_cv_record,
        {},
    ) == "logistic_regression-enhanced-none"


@pytest.fixture
def isolated_tracking_client(tmp_path):

    database_path = (
        tmp_path / "tracking.db"
    ).as_posix()

    client = MlflowClient(
        tracking_uri=f"sqlite:///{database_path}"
    )

    artifact_dir = tmp_path / "artifacts"

    artifact_dir.mkdir()

    client.create_experiment(
        name="customer-churn-baseline",

        artifact_location=artifact_dir.as_uri(),
    )

    return client


@pytest.fixture
def historical_record(
    tmp_path,
    sample_cv_record,
):

    report_directory = (
        tmp_path / "reports" / "baseline"
    )

    report_directory.mkdir(
        parents=True
    )

    pd.DataFrame([
        sample_cv_record
    ]).to_csv(
        report_directory / "cv_summary.csv",
        index=False,
    )

    return {
        "experiment_key": "baseline",

        "run_name": "historical-logistic-test",

        "parameters": {
            "model": "logistic_regression",

            "feature_set": "enhanced",

            "model__class_weight": None,
        },

        "metrics": {
            "cv_average_precision_mean": 0.66,
        },

        "tags": {
            "run_origin": "historical_import",

            "source_phase": "06",
        },

        "source_records": {
            "baseline_cv": sample_cv_record,
        },
    }


def test_historical_import(
    isolated_tracking_client,
    historical_record,
    tmp_path,
):

    result = import_historical_record(
        isolated_tracking_client,

        historical_record,

        tmp_path / "reports",
    )

    assert result["status"] == "created"

    run = isolated_tracking_client.get_run(
        result["run_id"]
    )

    assert run.info.status == "FINISHED"

    assert run.data.metrics[
        "cv_average_precision_mean"
    ] == pytest.approx(0.66)

    assert run.data.params[
        "model__class_weight"
    ] == "null"


def test_duplicate_historical_import(
    isolated_tracking_client,
    historical_record,
    tmp_path,
):

    first = import_historical_record(
        isolated_tracking_client,

        historical_record,

        tmp_path / "reports",
    )

    second = import_historical_record(
        isolated_tracking_client,

        historical_record,

        tmp_path / "reports",
    )

    assert second["status"] == "reused"

    assert first["run_id"] == second["run_id"]


def test_changed_metric_creates_new_import(
    isolated_tracking_client,
    historical_record,
    tmp_path,
):

    first = import_historical_record(
        isolated_tracking_client,

        historical_record,

        tmp_path / "reports",
    )

    historical_record["metrics"][
        "cv_average_precision_mean"
    ] = 0.67

    second = import_historical_record(
        isolated_tracking_client,

        historical_record,

        tmp_path / "reports",
    )

    assert second["status"] == "created"

    assert first["run_id"] != second["run_id"]


def test_historical_artifact_manifest(
    isolated_tracking_client,
    historical_record,
    tmp_path,
):

    result = import_historical_record(
        isolated_tracking_client,

        historical_record,

        tmp_path / "reports",
    )

    artifacts = (
        isolated_tracking_client.list_artifacts(
            result["run_id"],
            path="provenance",
        )
    )

    artifact_paths = {
        artifact.path
        for artifact in artifacts
    }

    assert (
        "provenance/import_manifest.json"
        in artifact_paths
    )

    assert (
        "provenance/source_records.json"
        in artifact_paths
    )

@pytest.mark.parametrize(
    "model, feature_set, expected_label",
    [
        (
            "logistic_regression",
            "baseline",
            "Logistic - Balanced",
        ),
        (
            "logistic_regression",
            "enhanced",
            "Logistic - Enhanced Balanced",
        ),
        (
            "decision_tree",
            "baseline",
            "Decision Tree - Balanced",
        ),
        (
            "decision_tree",
            "enhanced",
            "Decision Tree - Enhanced Balanced",
        ),
    ],
)
def test_historical_balanced_strategy_alias(
    model,
    feature_set,
    expected_label,
):

    record = {
        "model": model,
        "feature_set": feature_set,
        "imbalance_strategy": "balanced",
    }

    mapping = {
        (
            model,
            feature_set,
            "class_weight",
        ): expected_label,
    }

    assert get_configuration_label(
        record,
        mapping,
    ) == expected_label


def test_exact_strategy_match_has_priority():

    record = {
        "model": "logistic_regression",
        "feature_set": "baseline",
        "imbalance_strategy": "balanced",
    }

    mapping = {
        (
            "logistic_regression",
            "baseline",
            "balanced",
        ): "Exact Match",

        (
            "logistic_regression",
            "baseline",
            "class_weight",
        ): "Alias Match",
    }

    assert get_configuration_label(
        record,
        mapping,
    ) == "Exact Match"