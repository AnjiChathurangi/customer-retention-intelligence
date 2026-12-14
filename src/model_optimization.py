import numpy as np
import pandas as pd
import optuna

from pathlib import Path

from optuna.samplers import TPESampler

from sklearn.model_selection import cross_val_score

from src.model_config import (
    RANDOM_STATE,
    PRIMARY_METRIC,
    FEATURE_SETS,
    MODEL_SCALING,
    OPTIMIZATION_MODEL_NAMES,
    OPTIMIZATION_DIRECTION,
    OPTIMIZATION_TRIALS,
    OPTIMIZATION_N_JOBS,
    OPTIMIZATION_SAMPLER_SEED,
    OPTIMIZATION_DB_PATH,
    OPTIMIZATION_STUDY_VERSION
)

from src.model_training import (
    build_baseline_classifier,
    build_advanced_classifier,
    build_classification_pipeline
)

from src.model_evaluation import (
    build_cv_splitter
)

def build_optimization_storage_url(
    database_path=OPTIMIZATION_DB_PATH
):
    """
    Create a SQLite storage URL for Optuna.
    """

    database_path = Path(
        database_path
    ).resolve()

    database_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    return (
        f"sqlite:///{database_path.as_posix()}"
    )

def create_optimization_study(
    model_name,
    persistent=False,
    database_path=OPTIMIZATION_DB_PATH
):
    """
    Create an in-memory or persistent
    Optuna optimization study.
    """

    if model_name not in OPTIMIZATION_MODEL_NAMES:

        raise ValueError(
            f"Unsupported optimization model: {model_name}. "
            f"Supported models: {OPTIMIZATION_MODEL_NAMES}"
        )

    sampler = TPESampler(
        seed=OPTIMIZATION_SAMPLER_SEED
    )

    study_name = f"{model_name}_optimization"

    storage = None

    if persistent:

        storage = build_optimization_storage_url(
            database_path
        )

        study_name = (
            f"{study_name}_"
            f"{OPTIMIZATION_STUDY_VERSION}"
        )

    study = optuna.create_study(
        study_name=study_name,
        direction=OPTIMIZATION_DIRECTION,
        sampler=sampler,
        pruner=optuna.pruners.NopPruner(),
        storage=storage,
        load_if_exists=persistent
    )

    return study

def suggest_logistic_regression_parameters(trial):
    """
    Suggest Logistic Regression hyperparameters
    for an Optuna trial.
    """

    parameters = {

        "C": trial.suggest_float(
            "C",
            0.001,
            100.0,
            log=True
        ),

        "class_weight": trial.suggest_categorical(
            "class_weight",
            [None, "balanced"]
        )

    }


    return parameters

def suggest_random_forest_parameters(trial):
    """
    Suggest Random Forest hyperparameters
    for an Optuna trial.
    """

    parameters = {

        "n_estimators": trial.suggest_int(
            "n_estimators",
            100,
            500,
            step=100
        ),

        "max_depth": trial.suggest_int(
            "max_depth",
            3,
            20
        ),

        "min_samples_split": trial.suggest_int(
            "min_samples_split",
            2,
            30
        ),

        "min_samples_leaf": trial.suggest_int(
            "min_samples_leaf",
            1,
            20
        ),

        "max_features": trial.suggest_categorical(
            "max_features",
            ["sqrt", "log2", 0.5]
        ),

        "class_weight": trial.suggest_categorical(
            "class_weight",
            [None, "balanced"]
        )

    }


    return parameters

def suggest_gradient_boosting_parameters(trial):
    """
    Suggest Gradient Boosting hyperparameters
    for an Optuna trial.
    """

    return {
        "n_estimators": trial.suggest_int(
            "n_estimators", 50, 400, step=50
        ),

        "learning_rate": trial.suggest_float(
            "learning_rate", 0.01, 0.2, log=True
        ),

        "max_depth": trial.suggest_int(
            "max_depth", 1, 5
        ),

        "min_samples_split": trial.suggest_int(
            "min_samples_split", 2, 30
        ),

        "min_samples_leaf": trial.suggest_int(
            "min_samples_leaf", 1, 30
        ),

        "subsample": trial.suggest_float(
            "subsample", 0.6, 1.0
        )
    }

def suggest_xgboost_parameters(trial):
    """
    Suggest XGBoost hyperparameters
    for an Optuna trial.
    """

    return {
        "n_estimators": trial.suggest_int(
            "n_estimators", 100, 500, step=50
        ),

        "learning_rate": trial.suggest_float(
            "learning_rate", 0.01, 0.2, log=True
        ),

        "max_depth": trial.suggest_int(
            "max_depth", 2, 6
        ),

        "min_child_weight": trial.suggest_int(
            "min_child_weight", 1, 15
        ),

        "subsample": trial.suggest_float(
            "subsample", 0.6, 1.0
        ),

        "colsample_bytree": trial.suggest_float(
            "colsample_bytree", 0.6, 1.0
        ),

        "gamma": trial.suggest_float(
            "gamma", 0.0, 5.0
        ),

        "reg_alpha": trial.suggest_float(
            "reg_alpha", 0.00001, 10.0, log=True
        ),

        "reg_lambda": trial.suggest_float(
            "reg_lambda", 0.001, 10.0, log=True
        )
    }

def suggest_lightgbm_parameters(trial):
    """
    Suggest LightGBM hyperparameters
    for an Optuna trial.
    """

    max_depth = trial.suggest_int(
        "max_depth", 2, 6
    )

    max_leaves = min(
        64,
        2 ** max_depth
    )

    return {
        "n_estimators": trial.suggest_int(
            "n_estimators", 100, 500, step=50
        ),

        "learning_rate": trial.suggest_float(
            "learning_rate", 0.01, 0.2, log=True
        ),

        "max_depth": max_depth,

        "num_leaves": trial.suggest_int(
            "num_leaves", 4, max_leaves
        ),

        "min_child_samples": trial.suggest_int(
            "min_child_samples", 10, 100
        ),

        "subsample": trial.suggest_float(
            "subsample", 0.6, 1.0
        ),

        "colsample_bytree": trial.suggest_float(
            "colsample_bytree", 0.6, 1.0
        ),

        "reg_alpha": trial.suggest_float(
            "reg_alpha", 0.00001, 10.0, log=True
        ),

        "reg_lambda": trial.suggest_float(
            "reg_lambda", 0.001, 10.0, log=True
        ),

        "class_weight": trial.suggest_categorical(
            "class_weight", [None, "balanced"]
        )
    }

def suggest_model_parameters(trial, model_name):
    """
    Return model-specific hyperparameters
    suggested by an Optuna trial.
    """

    search_spaces = {
        "logistic_regression":
            suggest_logistic_regression_parameters,

        "random_forest":
            suggest_random_forest_parameters,

        "gradient_boosting":
            suggest_gradient_boosting_parameters,

        "xgboost":
            suggest_xgboost_parameters,

        "lightgbm":
            suggest_lightgbm_parameters
    }

    if model_name not in search_spaces:

        raise ValueError(
            f"Search space not implemented for: {model_name}"
        )

    return search_spaces[model_name](trial)



def build_optimized_model_pipeline(
    model_name,
    feature_set,
    parameters
):
    """
    Build a complete classification pipeline using
    the specified optimized hyperparameters.
    """

    if model_name not in OPTIMIZATION_MODEL_NAMES:

        raise ValueError(
            f"Unsupported optimization model: {model_name}"
        )


    if feature_set not in FEATURE_SETS:

        raise ValueError(
            f"Unsupported feature set: {feature_set}"
        )


    if model_name == "logistic_regression":

        classifier = build_baseline_classifier(
            model_name=model_name
        )


    else:

        classifier = build_advanced_classifier(
            model_name=model_name
        )


    classifier.set_params(
        **parameters
    )

    if model_name == "lightgbm":

        classifier.set_params(
            subsample_freq=1
        )


    pipeline = build_classification_pipeline(

        classifier=classifier,

        feature_set=feature_set,

        scale_numerical=MODEL_SCALING[model_name]

    )


    return pipeline


def create_objective(
    model_name,
    X,
    y
):
    """
    Create an Optuna objective function that evaluates
    model configurations using stratified cross-validation.
    """

    if model_name not in OPTIMIZATION_MODEL_NAMES:

        raise ValueError(
            f"Unsupported optimization model: {model_name}"
        )


    def objective(trial):

        feature_set = trial.suggest_categorical(

            "feature_set",

            list(FEATURE_SETS)

        )


        parameters = suggest_model_parameters(

            trial=trial,

            model_name=model_name

        )


        pipeline = build_optimized_model_pipeline(

            model_name=model_name,

            feature_set=feature_set,

            parameters=parameters

        )


        cv = build_cv_splitter()


        scores = cross_val_score(

            estimator=pipeline,

            X=X,

            y=y,

            cv=cv,

            scoring=PRIMARY_METRIC,

            n_jobs=OPTIMIZATION_N_JOBS,

            error_score="raise"

        )


        mean_score = float(
            np.mean(scores)
        )


        std_score = float(
            np.std(scores, ddof=1)
        )


        trial.set_user_attr(
            "cv_mean",
            mean_score
        )


        trial.set_user_attr(
            "cv_std",
            std_score
        )


        trial.set_user_attr(
            "fold_scores",
            scores.tolist()
        )


        return mean_score


    return objective

def run_model_optimization(
    model_name,
    X,
    y,
    n_trials=None,
    persistent=False,
    database_path=OPTIMIZATION_DB_PATH,
    show_progress_bar=True
):
    """
    Run or resume optimization until the requested
    number of completed trials is reached.
    """

    if model_name not in OPTIMIZATION_MODEL_NAMES:

        raise ValueError(
            f"Unsupported optimization model: {model_name}"
        )

    if n_trials is None:

        n_trials = OPTIMIZATION_TRIALS[
            model_name
        ]

    if (
        not isinstance(n_trials, int)
        or isinstance(n_trials, bool)
        or n_trials <= 0
    ):

        raise ValueError(
            "n_trials must be a positive integer."
        )

    study = create_optimization_study(
        model_name=model_name,
        persistent=persistent,
        database_path=database_path
    )

    completed_trials = sum(
        trial.state == optuna.trial.TrialState.COMPLETE
        for trial in study.trials
    )

    remaining_trials = max(
        0,
        n_trials - completed_trials
    )

    print(f"Model: {model_name}")
    print(f"Completed trials: {completed_trials}")
    print(f"Remaining trials: {remaining_trials}")

    if remaining_trials == 0:

        print("Optimization budget already completed.")

        return study

    objective = create_objective(
        model_name=model_name,
        X=X,
        y=y
    )

    study.optimize(
        objective,
        n_trials=remaining_trials,
        n_jobs=OPTIMIZATION_N_JOBS,
        show_progress_bar=show_progress_bar
    )

    return study

def extract_optimization_results(study):
    """
    Convert completed Optuna trials into a
    structured Pandas DataFrame.
    """

    records = []


    for trial in study.trials:

        if trial.state != optuna.trial.TrialState.COMPLETE:

            continue


        record = {

            "study_name": study.study_name,

            "trial_number": trial.number,

            "state": trial.state.name,

            "objective_value": trial.value,

            "cv_std": trial.user_attrs.get(
                "cv_std"
            ),

            "duration_seconds": (
                trial.duration.total_seconds()
                if trial.duration is not None
                else None
            )

        }


        for name, value in trial.params.items():

            record[f"param_{name}"] = value


        records.append(record)


    results = pd.DataFrame(records)


    if results.empty:

        return results


    results = (

        results

        .sort_values(
            "objective_value",
            ascending=False
        )

        .reset_index(drop=True)

    )


    return results

def build_best_trial_pipeline(
    model_name,
    study
):
    """
    Reconstruct an unfitted classification pipeline
    using the best completed Optuna trial.
    """

    best_parameters = study.best_params.copy()


    feature_set = best_parameters.pop(
        "feature_set"
    )


    pipeline = build_optimized_model_pipeline(

        model_name=model_name,

        feature_set=feature_set,

        parameters=best_parameters

    )


    return pipeline

