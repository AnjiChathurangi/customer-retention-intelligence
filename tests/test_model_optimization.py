import numpy as np
import optuna
import pytest

from optuna.trial import FixedTrial

from sklearn.base import clone
from sklearn.pipeline import Pipeline

from src.model_config import (
    RANDOM_STATE,
    N_SPLITS,
    OPTIMIZATION_MODEL_NAMES
)

from src.model_training import (
    load_training_data,
    prepare_training_data
)

from src.model_optimization import (
    create_optimization_study,
    build_optimization_storage_url,
    suggest_model_parameters,
    build_optimized_model_pipeline,
    create_objective,
    run_model_optimization,
    extract_optimization_results,
    build_best_trial_pipeline
)


@pytest.fixture(scope="module")
def optimization_training_sample():

    df = load_training_data()

    sample = (
        df.groupby("Churn", group_keys=False)
        .sample(
            n=40,
            random_state=RANDOM_STATE
        )
        .reset_index(drop=True)
    )

    return prepare_training_data(sample)

@pytest.mark.parametrize(
    "model_name",
    OPTIMIZATION_MODEL_NAMES
)
def test_study_creation(model_name):

    study = create_optimization_study(
        model_name
    )

    assert isinstance(
        study,
        optuna.study.Study
    )

    assert study.direction.name == "MAXIMIZE"

    assert isinstance(
        study.sampler,
        optuna.samplers.TPESampler
    )

    assert len(study.trials) == 0


def test_unsupported_optimization_model():

    with pytest.raises(ValueError):

        create_optimization_study(
            "unsupported_model"
        )


def test_sqlite_storage_url(tmp_path):

    database_path = (
        tmp_path / "studies" / "test.db"
    )

    storage_url = build_optimization_storage_url(
        database_path
    )

    assert storage_url.startswith("sqlite:///")

    assert database_path.parent.exists()

@pytest.mark.parametrize(
    "model_name",
    OPTIMIZATION_MODEL_NAMES
)
def test_search_space_and_pipeline(model_name):

    study = create_optimization_study(
        model_name
    )

    trial = study.ask()

    parameters = suggest_model_parameters(
        trial,
        model_name
    )

    assert isinstance(parameters, dict)

    assert len(parameters) > 0

    pipeline = build_optimized_model_pipeline(
        model_name=model_name,
        feature_set="baseline",
        parameters=parameters
    )

    assert isinstance(pipeline, Pipeline)

    assert list(pipeline.named_steps) == [
        "preprocessing",
        "classifier"
    ]

    classifier_parameters = (
        pipeline.named_steps["classifier"]
        .get_params()
    )

    for name, value in parameters.items():

        assert classifier_parameters[name] == value

    assert clone(pipeline) is not pipeline

@pytest.mark.parametrize(
    "max_depth",
    [2, 3, 4, 5, 6]
)
def test_lightgbm_leaf_constraint(max_depth):

    trial = FixedTrial({
        "n_estimators": 100,
        "learning_rate": 0.05,
        "max_depth": max_depth,
        "num_leaves": 2 ** max_depth,
        "min_child_samples": 10,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.01,
        "reg_lambda": 0.1,
        "class_weight": None
    })

    parameters = suggest_model_parameters(
        trial,
        "lightgbm"
    )

    assert parameters["num_leaves"] <= (
        2 ** parameters["max_depth"]
    )

    pipeline = build_optimized_model_pipeline(
        model_name="lightgbm",
        feature_set="baseline",
        parameters=parameters
    )

    classifier = pipeline.named_steps[
        "classifier"
    ]

    assert classifier.get_params()[
        "subsample_freq"
    ] == 1

@pytest.mark.parametrize(
    "model_name",
    OPTIMIZATION_MODEL_NAMES
)
def test_objective_function(
    model_name,
    optimization_training_sample
):

    X, y = optimization_training_sample

    study = create_optimization_study(
        model_name
    )

    objective = create_objective(
        model_name,
        X,
        y
    )

    study.optimize(
        objective,
        n_trials=1
    )

    trial = study.best_trial

    assert trial.state == (
        optuna.trial.TrialState.COMPLETE
    )

    assert 0 <= trial.value <= 1

    assert len(
        trial.user_attrs["fold_scores"]
    ) == N_SPLITS

    assert np.isclose(
        trial.value,
        np.mean(
            trial.user_attrs["fold_scores"]
        )
    )

    assert trial.user_attrs["cv_std"] >= 0

def test_persistent_study_resume(
    tmp_path,
    optimization_training_sample
):

    X, y = optimization_training_sample

    database_path = tmp_path / "test_studies.db"

    first_study = run_model_optimization(
        model_name="logistic_regression",
        X=X,
        y=y,
        n_trials=1,
        persistent=True,
        database_path=database_path,
        show_progress_bar=False
    )

    assert database_path.exists()

    assert len(first_study.trials) == 1

    resumed_study = run_model_optimization(
        model_name="logistic_regression",
        X=X,
        y=y,
        n_trials=2,
        persistent=True,
        database_path=database_path,
        show_progress_bar=False
    )

    assert len(resumed_study.trials) == 2

    assert all(
        trial.state
        == optuna.trial.TrialState.COMPLETE
        for trial in resumed_study.trials
    )

    repeated_study = run_model_optimization(
        model_name="logistic_regression",
        X=X,
        y=y,
        n_trials=2,
        persistent=True,
        database_path=database_path,
        show_progress_bar=False
    )

    assert len(repeated_study.trials) == 2


def test_results_and_pipeline_reconstruction(
    optimization_training_sample
):

    X, y = optimization_training_sample

    study = run_model_optimization(
        model_name="logistic_regression",
        X=X,
        y=y,
        n_trials=2,
        show_progress_bar=False
    )

    results = extract_optimization_results(
        study
    )

    assert len(results) == 2

    assert results[
        "objective_value"
    ].is_monotonic_decreasing

    pipeline = build_best_trial_pipeline(
        "logistic_regression",
        study
    )

    expected_parameters = study.best_params.copy()

    expected_parameters.pop("feature_set")

    classifier_parameters = (
        pipeline.named_steps["classifier"]
        .get_params()
    )

    for name, value in expected_parameters.items():

        assert classifier_parameters[name] == value

@pytest.mark.parametrize(
    "n_trials",
    [0, -1, 1.5, True, "10"]
)
def test_invalid_trial_budget(
    n_trials,
    optimization_training_sample
):

    X, y = optimization_training_sample

    with pytest.raises(ValueError):

        run_model_optimization(
            model_name="logistic_regression",
            X=X,
            y=y,
            n_trials=n_trials
        )


def test_invalid_feature_set():

    with pytest.raises(ValueError):

        build_optimized_model_pipeline(
            model_name="logistic_regression",
            feature_set="invalid",
            parameters={}
        )

