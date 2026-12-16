"""Import historical model experiments without retraining."""

import json
import math

from pathlib import Path
from typing import Any

import pandas as pd

from src.model_config import (
    REPORTS_DIR,
    RANDOM_STATE,
    N_SPLITS,
    PRIMARY_METRIC,
    CLASSIFICATION_THRESHOLD,
    BASELINE_MODEL_NAMES,
    ADVANCED_MODEL_NAMES,
    OPTIMIZATION_MODEL_NAMES,
    OPTIMIZATION_TRIALS,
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


IDENTITY_COLUMNS = [
    "model",
    "feature_set",
    "imbalance_strategy",
]

IMPORT_SCHEMA_VERSION = "1.0"

MODEL_PHASES = {
    "baseline": "06",
    "advanced": "07",
    "optimization": "08",
}

REPORT_FILES = {
    "baseline_cv":
        "baseline/cv_summary.csv",

    "baseline_oof":
        "baseline/oof_metrics.csv",

    "baseline_generalization":
        "baseline/generalization_results.csv",

    "advanced_cv":
        "advanced/combined_cv_summary.csv",

    "advanced_oof":
        "advanced/combined_oof_metrics.csv",

    "advanced_business":
        "advanced/combined_business_comparison.csv",

    "optimization_summary":
        "optimization/optimization_summary.csv",

    "optimized_cv":
        "optimization/optimized_cv_summary.csv",

    "optimized_oof":
        "optimization/optimized_oof_metrics.csv",

    "optimized_generalization":
        "optimization/optimized_generalization.csv",

    "optimized_business":
        "optimization/optimized_business_comparison.csv",

    "optimization_trials":
        "optimization/optimization_trial_results.csv",
}

EVALUATION_METRICS = (
    "accuracy",
    "balanced_accuracy",
    "precision",
    "recall",
    "specificity",
    "f1",
    "roc_auc",
    "average_precision",
)

CONFUSION_METRICS = (
    "true_negatives",
    "false_positives",
    "false_negatives",
    "true_positives",
)


def validate_required_columns(
    dataframe: pd.DataFrame,
    required_columns: list[str],
    report_name: str,
) -> None:
    """Validate required report columns."""

    missing_columns = (
        set(required_columns)
        - set(dataframe.columns)
    )

    if missing_columns:
        raise ValueError(
            f"{report_name}: missing columns "
            f"{sorted(missing_columns)}"
        )


def validate_unique_keys(
    dataframe: pd.DataFrame,
    key_columns: list[str],
    report_name: str,
) -> None:
    """Reject missing or duplicated configuration keys."""

    validate_required_columns(
        dataframe,
        key_columns,
        report_name,
    )

    if dataframe[key_columns].isna().any().any():
        raise ValueError(
            f"{report_name}: missing identity values."
        )

    if dataframe.duplicated(
        subset=key_columns
    ).any():

        raise ValueError(
            f"{report_name}: duplicate configuration keys."
        )


def load_historical_reports(
    reports_dir: str | Path = REPORTS_DIR,
) -> dict[str, pd.DataFrame]:
    """Load existing historical CSV reports."""

    reports_dir = Path(reports_dir)

    reports = {}

    for name, relative_path in REPORT_FILES.items():

        path = reports_dir / relative_path

        if not path.is_file():
            raise FileNotFoundError(path)

        dataframe = pd.read_csv(path)

        if dataframe.empty:
            raise ValueError(
                f"Empty historical report: {name}"
            )

        if dataframe.duplicated().any():
            raise ValueError(
                f"Duplicate rows in report: {name}"
            )

        if (
            name != "optimization_trials"
            and dataframe.isna().any().any()
        ):
            raise ValueError(
                f"Unexpected missing values: {name}"
            )

        reports[name] = dataframe

    return reports


def load_best_configurations(
    reports_dir: str | Path = REPORTS_DIR,
) -> dict:
    """Load saved optimized model configurations."""

    path = (
        Path(reports_dir)
        / "optimization"
        / "best_model_configurations.json"
    )

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:

        configurations = json.load(file)

    if set(configurations) != set(
        OPTIMIZATION_MODEL_NAMES
    ):
        raise ValueError(
            "Unexpected optimized model families."
        )

    for model, configuration in configurations.items():

        required_keys = {
            "feature_set",
            "parameters",
            "best_average_precision",
            "study_name",
        }

        if not required_keys.issubset(configuration):
            raise ValueError(
                f"Incomplete configuration: {model}"
            )

    return configurations

def get_matching_record(
    dataframe: pd.DataFrame,
    identity: dict,
    required: bool = False,
) -> dict | None:
    """Find exactly one matching report record."""

    validate_required_columns(
        dataframe,
        list(identity),
        "matching report",
    )

    mask = pd.Series(
        True,
        index=dataframe.index,
    )

    for column, value in identity.items():

        mask &= dataframe[column].eq(value)

    matches = dataframe.loc[mask]

    if len(matches) > 1:
        raise ValueError(
            f"Ambiguous report match: {identity}"
        )

    if matches.empty:

        if required:
            raise ValueError(
                f"Missing report match: {identity}"
            )

        return None

    return matches.iloc[0].to_dict()


def get_configuration_identity(
    record: dict,
) -> dict:
    """Extract the composite model identity."""

    return {
        column: str(record[column])
        for column in IDENTITY_COLUMNS
    }


def extract_cv_metrics(
    record: dict,
) -> dict[str, float]:
    """Convert CV report metrics to MLflow names."""

    metrics = {}

    for key, value in record.items():

        if key.startswith("test_"):

            metric_name = (
                "cv_" + key.removeprefix("test_")
            )

        elif key.startswith("train_"):

            metric_name = "cv_" + key

        elif key.startswith(
            ("fit_time_", "score_time_")
        ):

            metric_name = "cv_" + key

        else:
            continue

        metrics[metric_name] = float(value)

    if "cv_average_precision_mean" not in metrics:
        raise ValueError(
            "Missing primary cross-validation metric."
        )

    return metrics


def extract_oof_metrics(
    record: dict | None,
) -> dict[str, float]:
    """Extract available out-of-fold metrics."""

    if record is None:
        return {}

    supported_metrics = (
        EVALUATION_METRICS
        + CONFUSION_METRICS
    )

    return {
        f"oof_{key}": float(record[key])
        for key in supported_metrics
        if key in record
    }


def extract_generalization_metrics(
    record: dict | None,
) -> dict[str, float]:
    """Extract train-validation performance gaps."""

    if record is None:
        return {}

    return {
        f"generalization_{key}": float(value)
        for key, value in record.items()
        if key.endswith("_gap")
    }


def extract_business_metrics(
    record: dict | None,
) -> dict[str, float]:
    """Extract historical customer flagging metrics."""

    if record is None:
        return {}

    supported_metrics = (
        "precision",
        "recall",
        "f1",
        "average_precision",
        "customers_flagged",
        "flagged_percentage",
    ) + CONFUSION_METRICS

    return {
        f"business_{key}": float(record[key])
        for key in supported_metrics
        if key in record
    }


def build_configuration_mapping(
    advanced_cv: pd.DataFrame,
) -> dict:
    """Map composite identities to saved configuration labels."""

    validate_unique_keys(
        advanced_cv,
        IDENTITY_COLUMNS,
        "advanced_cv",
    )

    validate_unique_keys(
        advanced_cv,
        ["configuration"],
        "advanced_cv",
    )

    return {
        tuple(row[column] for column in IDENTITY_COLUMNS):
            row["configuration"]

        for row in advanced_cv.to_dict("records")
    }


def get_configuration_label(
    record: dict,
    configuration_mapping: dict,
) -> str:
    """Resolve a configuration's historical display label."""

    if "configuration" in record:
        return str(record["configuration"])

    identity = tuple(
        record[column]
        for column in IDENTITY_COLUMNS
    )

    # Attempt an exact configuration match.
    if identity in configuration_mapping:
        return configuration_mapping[identity]

    # Reconcile historical imbalance strategy labels.
    model, feature_set, imbalance_strategy = identity

    strategy_aliases = {
        "balanced": "class_weight",
        "class_weight": "balanced",
    }

    alternative_strategy = strategy_aliases.get(
        imbalance_strategy
    )

    if alternative_strategy is not None:

        alternative_identity = (
            model,
            feature_set,
            alternative_strategy,
        )

        if alternative_identity in configuration_mapping:

            return configuration_mapping[
                alternative_identity
            ]

    # Handle the original dummy classifier.
    if identity == ("dummy", "baseline", "none"):
        return "Dummy"

    # Preserve a unique fallback label.
    return "-".join(map(str, identity))



def build_historical_records(
    reports: dict[str, pd.DataFrame],
    best_configurations: dict,
) -> list[dict[str, Any]]:
    """Construct historical runs from validated reports."""

    records = []

    configuration_mapping = (
        build_configuration_mapping(
            reports["advanced_cv"]
        )
    )

    for report_name in (
        "baseline_cv",
        "advanced_cv",
        "optimized_cv",
        "baseline_generalization",
        "advanced_oof",
        "optimized_oof",
    ):

        validate_unique_keys(
            reports[report_name],
            IDENTITY_COLUMNS,
            report_name,
        )

    for report_name in (
        "baseline_oof",
        "advanced_business",
        "optimized_generalization",
    ):

        validate_unique_keys(
            reports[report_name],
            ["configuration"],
            report_name,
        )

    validate_unique_keys(
        reports["optimization_summary"],
        ["model"],
        "optimization_summary",
    )

    validate_unique_keys(
        reports["optimization_trials"],
        ["study_name", "trial_number"],
        "optimization_trials",
    )

    optimized_business = reports[
        "optimized_business"
    ].loc[
        reports["optimized_business"][
            "development_stage"
        ].eq("optimized")
    ]

    validate_unique_keys(
        optimized_business,
        ["configuration", "model"],
        "optimized_business",
    )

    stage_definitions = (
        (
            "baseline",
            "baseline_cv",
            BASELINE_MODEL_NAMES,
        ),
        (
            "advanced",
            "advanced_cv",
            ADVANCED_MODEL_NAMES,
        ),
        (
            "optimization",
            "optimized_cv",
            OPTIMIZATION_MODEL_NAMES,
        ),
    )

    for stage, cv_report, model_names in stage_definitions:

        stage_dataframe = reports[cv_report].loc[
            reports[cv_report]["model"].isin(model_names)
        ]

        for cv_record in stage_dataframe.to_dict("records"):

            identity = get_configuration_identity(
                cv_record
            )

            model = identity["model"]

            configuration = get_configuration_label(
                cv_record,
                configuration_mapping,
            )

            parameters = {
                **identity,
                "random_state": RANDOM_STATE,
                "cv_n_splits": N_SPLITS,
                "primary_metric": PRIMARY_METRIC,
                "classification_threshold":
                    CLASSIFICATION_THRESHOLD,
            }

            metrics = extract_cv_metrics(
                cv_record
            )

            source_records = {
                cv_report: cv_record,
            }

            if stage == "baseline":

                oof_record = get_matching_record(
                    reports["baseline_oof"],
                    {"configuration": configuration},
                )

                generalization_record = (
                    get_matching_record(
                        reports["baseline_generalization"],
                        identity,
                        required=True,
                    )
                )

                business_record = None

                source_records.update({
                    "baseline_oof": oof_record,
                    "baseline_generalization":
                        generalization_record,
                })

            elif stage == "advanced":

                oof_record = get_matching_record(
                    reports["advanced_oof"],
                    identity,
                )

                generalization_record = None

                business_record = get_matching_record(
                    reports["advanced_business"],
                    {"configuration": configuration},
                )

                source_records.update({
                    "advanced_oof": oof_record,
                    "advanced_business": business_record,
                })

            else:

                oof_record = get_matching_record(
                    reports["optimized_oof"],
                    identity,
                    required=True,
                )

                generalization_record = (
                    get_matching_record(
                        reports["optimized_generalization"],
                        {
                            "configuration": configuration,
                            "model": model,
                        },
                        required=True,
                    )
                )

                business_record = get_matching_record(
                    optimized_business,
                    {
                        "configuration": configuration,
                        "model": model,
                    },
                    required=True,
                )

                optimization_record = (
                    get_matching_record(
                        reports["optimization_summary"],
                        {"model": model},
                        required=True,
                    )
                )

                saved_configuration = (
                    best_configurations[model]
                )

                if (
                    saved_configuration["feature_set"]
                    != identity["feature_set"]
                ):
                    raise ValueError(
                        f"Feature set mismatch: {model}"
                    )

                if (
                    optimization_record["feature_set"]
                    != identity["feature_set"]
                ):
                    raise ValueError(
                        f"Optimization report mismatch: {model}"
                    )

                best_ap = float(
                    saved_configuration[
                        "best_average_precision"
                    ]
                )

                reported_ap = float(
                    optimization_record[
                        "optimized_average_precision"
                    ]
                )

                if not math.isclose(
                    best_ap,
                    reported_ap,
                    rel_tol=1e-9,
                    abs_tol=1e-12,
                ):
                    raise ValueError(
                        f"Optimization metric mismatch: {model}"
                    )

                reported_parameters = json.loads(
                    optimization_record["best_parameters"]
                )

                reported_feature_set = (
                    reported_parameters.pop(
                        "feature_set",
                        None,
                    )
                )

                if (
                    reported_feature_set
                    != identity["feature_set"]
                    or reported_parameters
                    != saved_configuration["parameters"]
                ):
                    raise ValueError(
                        f"Hyperparameter mismatch: {model}"
                    )

                parameters.update({
                    "study_name":
                        saved_configuration["study_name"],

                    "best_trial_number":
                        int(optimization_record[
                            "best_trial_number"
                        ]),

                    "planned_trials":
                        OPTIMIZATION_TRIALS[model],
                })

                parameters.update({
                    f"model__{key}": value

                    for key, value in saved_configuration[
                        "parameters"
                    ].items()
                })

                metrics.update({
                    "optimization_best_average_precision":
                        best_ap,

                    "optimization_average_precision_std":
                        float(optimization_record[
                            "optimized_ap_std"
                        ]),

                    "optimization_completed_trials":
                        float(optimization_record[
                            "completed_trials"
                        ]),

                    "optimization_total_trial_seconds":
                        float(optimization_record[
                            "total_trial_seconds"
                        ]),
                })

                source_records.update({
                    "optimized_oof": oof_record,

                    "optimized_generalization":
                        generalization_record,

                    "optimized_business":
                        business_record,

                    "optimization_summary":
                        optimization_record,

                    "best_model_configuration":
                        saved_configuration,
                })

            metrics.update(
                extract_oof_metrics(oof_record)
            )

            metrics.update(
                extract_generalization_metrics(
                    generalization_record
                )
            )

            metrics.update(
                extract_business_metrics(
                    business_record
                )
            )

            tags = {
                "run_origin": "historical_import",

                "source_phase": MODEL_PHASES[stage],

                "development_stage": stage,

                "configuration": configuration,

                "model_artifact_logged": "false",

                "evaluation_strategy":
                    "stratified_5_fold_cv",

                "oof_available":
                    str(oof_record is not None).lower(),

                "hyperparameter_source": (
                    "saved_optimization_configuration"
                    if stage == "optimization"
                    else "configuration_identity_only"
                ),
            }

            records.append({
                "experiment_key": stage,

                "run_name": (
                    f"{model}-"
                    f"{identity['feature_set']}-"
                    f"{identity['imbalance_strategy']}"
                    + (
                        "-optimized"
                        if stage == "optimization"
                        else ""
                    )
                ),

                "parameters": parameters,

                "metrics": metrics,

                "tags": tags,

                "source_records": source_records,
            })

    return records


def import_historical_record(
    client,
    record: dict,
    reports_dir: str | Path = REPORTS_DIR,
) -> dict:
    """Import one historical run or reuse an existing run."""

    reports_dir = Path(reports_dir)

    experiment_key = record["experiment_key"]

    experiment_id = get_or_create_experiment(
        client,
        experiment_key,
    )

    source_checksums = {}

    artifact_paths = {}

    for source_name, source_record in (
        record["source_records"].items()
    ):

        if source_record is None:
            continue

        if source_name in REPORT_FILES:

            relative_path = REPORT_FILES[source_name]

        elif source_name == "best_model_configuration":

            relative_path = (
                "optimization/"
                "best_model_configurations.json"
            )

        else:
            raise ValueError(
                f"Unknown source: {source_name}"
            )

        path = reports_dir / relative_path

        source_checksums[relative_path] = (
            calculate_file_sha256(path)
        )

        artifact_paths[relative_path] = path

    import_payload = {
        "schema_version": IMPORT_SCHEMA_VERSION,

        "experiment_key": experiment_key,

        "run_name": record["run_name"],

        "parameters": record["parameters"],

        "metrics": record["metrics"],

        "tags": record["tags"],

        "source_checksums": source_checksums,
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
            "experiment": experiment_key,

            "run_name": record["run_name"],

            "run_id": existing_run_id,

            "status": "reused",
        }

    tags = {
        **record["tags"],

        "import_id": import_id,

        "import_schema_version":
            IMPORT_SCHEMA_VERSION,
    }

    with tracked_run(
        client=client,
        experiment_id=experiment_id,
        run_name=record["run_name"],
        tags=tags,
    ) as run_id:

        mlflow_parameters = {
            key: (
                "null" if value is None else value
            )

            for key, value in record[
                "parameters"
            ].items()
        }

        log_parameters(
            client,
            run_id,
            mlflow_parameters,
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
            artifact_file=(
                "configuration/model_configuration.json"
            ),
        )

        log_configuration(
            client,
            run_id,
            record["source_records"],
            artifact_file=(
                "provenance/source_records.json"
            ),
        )

        log_configuration(
            client,
            run_id,
            import_payload,
            artifact_file=(
                "provenance/import_manifest.json"
            ),
        )

        for relative_path, path in artifact_paths.items():

            artifact_directory = (
                "reports/"
                + Path(relative_path).parent.as_posix()
            )

            log_report_artifact(
                client,
                run_id,
                path,
                artifact_path=artifact_directory,
            )

    return {
        "experiment": experiment_key,

        "run_name": record["run_name"],

        "run_id": run_id,

        "status": "created",
    }


def import_historical_experiments(
    client,
    reports_dir: str | Path = REPORTS_DIR,
) -> pd.DataFrame:
    """Import baseline, advanced and optimized experiments."""

    reports = load_historical_reports(
        reports_dir
    )

    best_configurations = (
        load_best_configurations(
            reports_dir
        )
    )

    records = build_historical_records(
        reports,
        best_configurations,
    )

    results = []

    for record in records:

        result = import_historical_record(
            client,
            record,
            reports_dir,
        )

        results.append(result)

    return pd.DataFrame(results)