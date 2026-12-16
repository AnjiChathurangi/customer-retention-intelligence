"""Historical calibration and decision experiment tracking."""

from pathlib import Path
from typing import Any

import math
import json

import pandas as pd

from src.model_config import (
    REPORTS_DIR,
    RANDOM_STATE,
    CALIBRATION_N_SPLITS,
    CHURN_LOSS,
    RETENTION_CONTACT_COST,
    RETENTION_SUCCESS_RATE,
    RETENTION_CAPACITY,
)

from src.historical_experiments import (
    validate_required_columns,
    validate_unique_keys,
)

from src.experiment_tracking import (
    get_or_create_experiment,
    tracked_run,
    log_parameters,
    log_metrics,
    log_configuration,
    log_report_artifact,
    calculate_file_sha256,
    build_import_id,
    find_existing_import,
)


DECISION_IMPORT_SCHEMA_VERSION = "1.0"


DECISION_REPORT_FILES = {

    "calibration_results":
        "optimization/calibration_results.csv",

    "calibration_comparison":
        "optimization/calibration_comparison.csv",

    "selected_calibration":
        "optimization/selected_calibration.csv",

    "threshold_results":
        "optimization/threshold_results.csv",

    "classification_threshold_summary":
        "optimization/classification_threshold_summary.csv",

    "business_threshold_summary":
        "optimization/business_threshold_summary.csv",

    "capacity_comparison":
        "optimization/capacity_comparison.csv",

    "sensitivity_summary":
        "optimization/sensitivity_summary.csv",

    "decision_candidate_summary":
        "optimization/decision_candidate_summary.csv",

    "test_classification_results":
        "final/test_classification_results.csv",

    "test_probability_results":
        "final/test_probability_results.csv",

    "final_performance_comparison":
        "final/final_performance_comparison.csv",

    "test_business_results":
        "final/test_business_results.csv",
}


PROBABILITY_METRICS = (
    "brier_score",
    "log_loss",
    "roc_auc",
    "average_precision",
)


CLASSIFICATION_METRICS = (
    "accuracy",
    "balanced_accuracy",
    "precision",
    "recall",
    "specificity",
    "f1",
    "roc_auc",
    "average_precision",
    "true_negatives",
    "false_positives",
    "false_negatives",
    "true_positives",
)


BUSINESS_METRICS = (
    "customers_flagged",
    "flagged_percentage",
    "expected_retained_customers",
    "campaign_cost",
    "remaining_churn_loss",
    "total_cost",
    "no_action_cost",
    "net_savings",
    "roi",
)


BUSINESS_ASSUMPTIONS = {
    "churn_loss": CHURN_LOSS,
    "contact_cost": RETENTION_CONTACT_COST,
    "success_rate": RETENTION_SUCCESS_RATE,
    "capacity": RETENTION_CAPACITY,
}


def load_decision_reports(
    reports_dir: Path = REPORTS_DIR,
) -> dict[str, pd.DataFrame]:
    """Load saved calibration and decision reports."""

    reports = {}

    for name, relative_path in (
        DECISION_REPORT_FILES.items()
    ):

        path = Path(reports_dir) / relative_path

        if not path.is_file():

            raise FileNotFoundError(
                f"Missing historical report: {path}"
            )

        df = pd.read_csv(path)

        if df.empty:

            raise ValueError(
                f"Empty historical report: {name}"
            )

        if df.duplicated().any():

            raise ValueError(
                f"Duplicate rows detected: {name}"
            )

        if name != "threshold_results":

            if df.isna().any().any():

                raise ValueError(
                    f"Missing values detected: {name}"
                )

        reports[name] = df

    return reports


def extract_prefixed_metrics(
    record: dict[str, Any],
    metric_names: tuple[str, ...],
    prefix: str,
) -> dict[str, float]:
    """Extract finite metrics with an evaluation prefix."""

    metrics = {}

    for name in metric_names:

        if name not in record:

            raise ValueError(
                f"Required metric missing: {name}"
            )

        value = float(record[name])

        if not math.isfinite(value):

            raise ValueError(
                f"Non-finite metric: {name}"
            )

        metrics[f"{prefix}_{name}"] = value

    return metrics


def validate_decision_reports(
    reports: dict[str, pd.DataFrame],
) -> None:
    """Validate historical evaluation identities."""

    report_keys = {

        "calibration_results": [
            "model",
            "calibration_method",
        ],

        "calibration_comparison": [
            "model",
        ],

        "selected_calibration": [
            "model",
        ],

        "threshold_results": [
            "model",
            "calibration_method",
            "threshold",
        ],

        "classification_threshold_summary": [
            "model",
            "threshold_strategy",
        ],

        "business_threshold_summary": [
            "model",
            "threshold_strategy",
        ],

        "capacity_comparison": [
            "model",
        ],

        "sensitivity_summary": [
            "model",
        ],

        "decision_candidate_summary": [
            "model",
        ],

        "test_classification_results": [
            "threshold_strategy",
        ],

        "test_probability_results": [
            "model",
            "calibration_method",
        ],

        "final_performance_comparison": [
            "metric",
        ],

        "test_business_results": [
            "decision_strategy",
        ],
    }

    for name, keys in report_keys.items():

        validate_required_columns(
            reports[name],
            keys,
            name,
        )

        validate_unique_keys(
            reports[name],
            keys,
            name,
        )


def validate_threshold_missing_values(
    threshold_report: pd.DataFrame,
) -> None:
    """Allow undefined ROI only for zero-cost campaigns."""

    validate_required_columns(
        threshold_report,
        ["roi", "campaign_cost"],
        "threshold_results",
    )

    other_columns = threshold_report.drop(
        columns=["roi"]
    )

    if other_columns.isna().any().any():
        raise ValueError(
            "Unexpected missing threshold metrics."
        )

    missing_roi = threshold_report.loc[
        threshold_report["roi"].isna()
    ]

    if not (
        missing_roi["campaign_cost"] == 0
    ).all():

        raise ValueError(
            "Missing ROI with non-zero campaign cost."
        )


def build_calibration_records(
    reports: dict[str, pd.DataFrame],
) -> list[dict]:
    """Prepare historical calibration runs."""

    selected_methods = (
        reports["selected_calibration"]
        .set_index("model")["calibration_method"]
        .to_dict()
    )

    records = []

    for row in reports[
        "calibration_results"
    ].to_dict("records"):

        model = row["model"]

        method = row["calibration_method"]

        is_selected = (
            selected_methods[model] == method
        )

        parameters = {
            "model": model,
            "calibration_method": method,
            "random_state": RANDOM_STATE,
            "primary_metric": "brier_score",
        }

        if method != "uncalibrated":

            parameters["calibration_n_splits"] = (
                CALIBRATION_N_SPLITS
            )

        records.append({

            "experiment_key": "calibration",

            "run_name": (
                f"{model}-{method}"
            ),

            "parameters": parameters,

            "metrics": extract_prefixed_metrics(
                row,
                PROBABILITY_METRICS,
                "oof",
            ),

            "tags": {
                "run_origin": "historical_import",
                "source_phase": "08",
                "evaluation_dataset": "development_oof",
                "run_type": "calibration_evaluation",
                "selected_calibration": str(
                    is_selected
                ).lower(),
                "model_artifact_logged": "false",
            },

            "source_records": {
                "calibration_results": row,
            },

            "report_names": [
                "calibration_results",
                "calibration_comparison",
                "selected_calibration",
            ],
        })

    return records


def build_policy_records(
    reports: dict[str, pd.DataFrame],
) -> list[dict]:
    """Prepare historical decision policy runs."""

    records = []

    report_types = {

        "classification_threshold_summary":
            "classification_threshold",

        "business_threshold_summary":
            "business_threshold",

        "capacity_comparison":
            "capacity_prioritization",
    }

    for report_name, policy_type in (
        report_types.items()
    ):

        for row in reports[
            report_name
        ].to_dict("records"):

            model = row["model"]

            method = row["calibration_method"]

            strategy = row.get(
                "threshold_strategy",
                "capacity_prioritization",
            )

            parameters = {

                "model": model,

                "calibration_method": method,

                "policy_type": policy_type,

                "decision_strategy": strategy,

                **BUSINESS_ASSUMPTIONS,
            }

            if "threshold" in row:

                parameters["threshold"] = float(
                    row["threshold"]
                )

            if "capacity" in row:

                parameters["capacity"] = float(
                    row["capacity"]
                )

            metrics = extract_prefixed_metrics(
                row,
                CLASSIFICATION_METRICS,
                "oof",
            )

            metrics.update(
                extract_prefixed_metrics(
                    row,
                    BUSINESS_METRICS,
                    "oof_business",
                )
            )

            records.append({

                "experiment_key":
                    "decision_policy",

                "run_name": (
                    f"{model}-"
                    f"{policy_type}-"
                    f"{strategy}"
                ),

                "parameters": parameters,

                "metrics": metrics,

                "tags": {

                    "run_origin":
                        "historical_import",

                    "source_phase": "08",

                    "evaluation_dataset":
                        "development_oof",

                    "run_type":
                        "decision_policy_evaluation",

                    "business_results":
                        "simulated",

                    "model_artifact_logged":
                        "false",
                },

                "source_records": {
                    report_name: row,
                },

                "report_names": [
                    report_name,
                ],
            })

    return records


def build_decision_archive_record(
    reports: dict[str, pd.DataFrame],
) -> dict:
    """Archive the complete historical decision analysis."""

    threshold_report = reports[
        "threshold_results"
    ]

    validate_threshold_missing_values(
        threshold_report
    )

    return {

        "experiment_key": "decision_policy",

        "run_name": "decision-evaluation-archive",

        "parameters": {

            "model_families": int(
                threshold_report["model"].nunique()
            ),

            "threshold_min": float(
                threshold_report["threshold"].min()
            ),

            "threshold_max": float(
                threshold_report["threshold"].max()
            ),

            **BUSINESS_ASSUMPTIONS,
        },

        "metrics": {

            "threshold_evaluations": len(
                threshold_report
            ),

            "undefined_roi_count": int(
                threshold_report["roi"]
                .isna()
                .sum()
            ),

            "sensitivity_model_count": len(
                reports["sensitivity_summary"]
            ),

            "candidate_model_count": len(
                reports["decision_candidate_summary"]
            ),
        },

        "tags": {

            "run_origin": "historical_import",

            "source_phase": "08",

            "run_type": "decision_archive",

            "evaluation_dataset": "development_oof",

            "business_results": "simulated",

            "model_artifact_logged": "false",
        },

        "source_records": {},

        "report_names": [

            "threshold_results",

            "classification_threshold_summary",

            "business_threshold_summary",

            "capacity_comparison",

            "sensitivity_summary",

            "decision_candidate_summary",
        ],
    }


def build_production_evaluation_record(
    reports: dict[str, pd.DataFrame],
    reports_dir: Path = REPORTS_DIR,
) -> dict:
    """Prepare the frozen held-out evaluation record."""

    configuration_path = (
        Path(reports_dir)
        / "final"
        / "frozen_model_configuration.json"
    )

    with configuration_path.open(
        "r",
        encoding="utf-8",
    ) as file:

        configuration = json.load(file)

    metrics = {}

    source_records = {
        "frozen_model_configuration":
            configuration,
    }

    for row in reports[
        "test_classification_results"
    ].to_dict("records"):

        strategy = row["threshold_strategy"]

        metrics.update(
            extract_prefixed_metrics(
                row,
                CLASSIFICATION_METRICS,
                f"test_{strategy}",
            )
        )

        if strategy == "production":

            if not math.isclose(
                float(row["threshold"]),
                float(
                    configuration[
                        "classification_threshold"
                    ]
                ),
            ):

                raise ValueError(
                    "Production threshold mismatch."
                )

    probability_report = reports[
        "test_probability_results"
    ]

    if len(probability_report) != 1:

        raise ValueError(
            "Expected one final probability record."
        )

    probability_record = (
        probability_report
        .iloc[0]
        .to_dict()
    )

    if (
        probability_record["model"]
        != configuration["model_name"]
    ):

        raise ValueError(
            "Production model mismatch."
        )

    if (
        probability_record["calibration_method"]
        != configuration["calibration_method"]
    ):

        raise ValueError(
            "Production calibration mismatch."
        )

    metrics.update(
        extract_prefixed_metrics(
            probability_record,
            PROBABILITY_METRICS,
            "test_probability",
        )
    )

    business_prefixes = {

        "default_threshold":
            "test_business_default",

        "production_threshold":
            "test_business_production",

        "capacity_prioritization":
            "test_capacity",
    }

    for row in reports[
        "test_business_results"
    ].to_dict("records"):

        strategy = row["decision_strategy"]

        prefix = business_prefixes[strategy]

        metrics.update(
            extract_prefixed_metrics(
                row,
                CLASSIFICATION_METRICS
                + BUSINESS_METRICS,
                prefix,
            )
        )

    parameters = {

        "model": configuration["model_name"],

        "model_version":
            configuration["model_version"],

        "feature_set":
            configuration["feature_set"],

        "calibration_method":
            configuration["calibration_method"],

        "calibration_n_splits":
            configuration["calibration_n_splits"],

        "classification_threshold":
            configuration["classification_threshold"],

        "random_state":
            configuration["random_state"],

        "optimization_average_precision":
            configuration[
                "optimization_average_precision"
            ],

        **configuration["business_assumptions"],
    }

    parameters.update({

        f"model__{name}": value

        for name, value in
        configuration["parameters"].items()
    })

    return {

        "experiment_key": "production",

        "run_name": (
            f"{configuration['model_name']}-"
            f"v{configuration['model_version']}-"
            "final-evaluation"
        ),

        "parameters": parameters,

        "metrics": metrics,

        "tags": {

            "run_origin": "historical_import",

            "source_phase": "08",

            "run_type": "production_evaluation",

            "evaluation_dataset": "held_out_test",

            "business_results": "simulated",

            "model_artifact_logged": "false",
        },

        "source_records": source_records,

        "report_names": [

            "test_classification_results",

            "test_probability_results",

            "final_performance_comparison",

            "test_business_results",
        ],
    }


def build_decision_records(
    reports: dict[str, pd.DataFrame],
    reports_dir: Path = REPORTS_DIR,
) -> list[dict]:
    """Build all historical decision tracking records."""

    validate_decision_reports(reports)

    validate_threshold_missing_values(
        reports["threshold_results"]
    )

    records = []

    records.extend(
        build_calibration_records(reports)
    )

    records.extend(
        build_policy_records(reports)
    )

    records.append(
        build_decision_archive_record(reports)
    )

    records.append(
        build_production_evaluation_record(
            reports,
            reports_dir,
        )
    )

    identities = [

        (
            record["experiment_key"],
            record["run_name"],
        )

        for record in records
    ]

    if len(identities) != len(set(identities)):

        raise ValueError(
            "Duplicate decision run identities."
        )

    return records


def import_decision_record(
    client,
    record: dict,
    reports_dir: Path = REPORTS_DIR,
) -> dict:
    """Import a decision record with provenance."""

    experiment_id = get_or_create_experiment(
        client,
        record["experiment_key"],
    )

    source_paths = {

        name: (
            Path(reports_dir)
            / DECISION_REPORT_FILES[name]
        )

        for name in record["report_names"]
    }

    if record["experiment_key"] == "production":

        source_paths[
            "frozen_model_configuration"
        ] = (
            Path(reports_dir)
            / "final"
            / "frozen_model_configuration.json"
        )

    source_checksums = {

        name: calculate_file_sha256(path)

        for name, path in source_paths.items()
    }

    import_payload = {

        "schema_version":
            DECISION_IMPORT_SCHEMA_VERSION,

        "experiment_key":
            record["experiment_key"],

        "run_name":
            record["run_name"],

        "parameters":
            record["parameters"],

        "metrics":
            record["metrics"],

        "tags":
            record["tags"],

        "source_checksums":
            source_checksums,
    }

    import_id = build_import_id(
        import_payload
    )

    existing_run_id = find_existing_import(
        client,
        experiment_id,
        import_id,
    )

    if existing_run_id is not None:

        return {

            "experiment":
                record["experiment_key"],

            "run_name":
                record["run_name"],

            "run_id":
                existing_run_id,

            "status": "reused",
        }

    tags = {

        **record["tags"],

        "import_id": import_id,

        "import_schema_version":
            DECISION_IMPORT_SCHEMA_VERSION,
    }

    with tracked_run(
        client=client,
        experiment_id=experiment_id,
        run_name=record["run_name"],
        tags=tags,
    ) as run_id:

        log_parameters(
            client,
            run_id,
            record["parameters"],
        )

        log_metrics(
            client,
            run_id,
            record["metrics"],
        )

        log_configuration(
            client,
            run_id,
            record["parameters"],
            "configuration/decision_configuration.json",
        )

        log_configuration(
            client,
            run_id,
            record["source_records"],
            "provenance/source_records.json",
        )

        log_configuration(
            client,
            run_id,
            import_payload,
            "provenance/import_manifest.json",
        )

        for path in source_paths.values():

            log_report_artifact(
                client,
                run_id,
                path,
                artifact_path=(
                    f"reports/{path.parent.name}"
                ),
            )

    return {

        "experiment":
            record["experiment_key"],

        "run_name":
            record["run_name"],

        "run_id": run_id,

        "status": "created",
    }


def import_decision_experiments(
    client,
    reports_dir: Path = REPORTS_DIR,
) -> pd.DataFrame:
    """Import all historical decision experiments."""

    reports = load_decision_reports(
        reports_dir
    )

    records = build_decision_records(
        reports,
        reports_dir,
    )

    results = [

        import_decision_record(
            client,
            record,
            reports_dir,
        )

        for record in records
    ]

    return pd.DataFrame(results)


