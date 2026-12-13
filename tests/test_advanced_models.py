"""
Automated tests for advanced machine learning
models in the Customer Retention Intelligence Platform.
"""

import numpy as np
import pytest

from sklearn.base import clone

from sklearn.ensemble import (
    RandomForestClassifier
)

from sklearn.pipeline import Pipeline

from sklearn.utils.validation import (
    check_is_fitted
)

from sklearn.exceptions import NotFittedError

from src.model_config import (
    RANDOM_STATE,
    ADVANCED_MODEL_NAMES,
    MODEL_SCALING
)

from src.model_training import (
    load_training_data,
    prepare_training_data,
    build_advanced_classifier,
    build_advanced_model_pipeline
)

from sklearn.ensemble import GradientBoostingClassifier

from xgboost import XGBClassifier

from lightgbm import LGBMClassifier


def test_random_forest_registered():

    assert "random_forest" in ADVANCED_MODEL_NAMES


def test_random_forest_scaling_disabled():

    assert MODEL_SCALING["random_forest"] is False


def test_random_forest_classifier_type():

    classifier = build_advanced_classifier(
        "random_forest"
    )

    assert isinstance(
        classifier,
        RandomForestClassifier
    )


def test_random_forest_default_parameters():

    classifier = build_advanced_classifier(
        "random_forest"
    )

    assert classifier.n_estimators == 200

    assert classifier.max_depth is None

    assert classifier.min_samples_split == 2

    assert classifier.min_samples_leaf == 1

    assert classifier.max_features == "sqrt"

    assert classifier.bootstrap is True

    assert classifier.random_state == RANDOM_STATE

    assert classifier.class_weight is None

    assert classifier.n_jobs == 1


@pytest.mark.parametrize(

    "class_weight",

    [

        None,

        "balanced",

        {0: 1.0, 1: 2.0}

    ]

)
def test_random_forest_class_weight(
    class_weight
):

    classifier = build_advanced_classifier(

        model_name="random_forest",

        class_weight=class_weight

    )

    assert classifier.class_weight == class_weight


def test_unsupported_advanced_model_rejected():

    with pytest.raises(

        ValueError,

        match="Unsupported advanced model"

    ):

        build_advanced_classifier(
            "invalid_model"
        )


@pytest.mark.parametrize(

    "feature_set",

    ["baseline", "enhanced"]

)
def test_random_forest_pipeline_structure(
    feature_set
):

    pipeline = build_advanced_model_pipeline(

        model_name="random_forest",

        feature_set=feature_set

    )

    assert isinstance(
        pipeline,
        Pipeline
    )

    assert list(pipeline.named_steps) == [

        "preprocessing",

        "classifier"

    ]

    assert isinstance(

        pipeline.named_steps["classifier"],

        RandomForestClassifier

    )


def test_random_forest_pipeline_class_weight():

    pipeline = build_advanced_model_pipeline(

        model_name="random_forest",

        class_weight="balanced"

    )

    assert (

        pipeline.named_steps[
            "classifier"
        ].class_weight

        == "balanced"

    )


def test_random_forest_pipeline_cloneable():

    pipeline = build_advanced_model_pipeline(
        "random_forest"
    )

    cloned_pipeline = clone(pipeline)

    assert cloned_pipeline is not pipeline

    assert (

        cloned_pipeline.named_steps["classifier"]

        is not

        pipeline.named_steps["classifier"]

    )

    assert (

        cloned_pipeline.get_params()["classifier__n_estimators"]

        == 200

    )


def test_random_forest_classifier_initially_unfitted():

    classifier = build_advanced_classifier(
        "random_forest"
    )

    with pytest.raises(NotFittedError):

        check_is_fitted(classifier)


@pytest.fixture(scope="module")
def customer_training_sample():

    df = load_training_data()

    sample = (

        df.groupby(

            "Churn",

            group_keys=False

        )

        .sample(

            n=40,

            random_state=RANDOM_STATE

        )

        .reset_index(drop=True)

    )

    return prepare_training_data(sample)


@pytest.mark.parametrize(

    "feature_set",

    ["baseline", "enhanced"]

)
def test_random_forest_pipeline_fit_predict(

    customer_training_sample,

    feature_set

):

    X, y = customer_training_sample

    pipeline = build_advanced_model_pipeline(

        model_name="random_forest",

        feature_set=feature_set

    )

    pipeline.set_params(

        classifier__n_estimators=10

    )

    pipeline.fit(X, y)

    predictions = pipeline.predict(X)

    probabilities = pipeline.predict_proba(X)

    assert predictions.shape == (len(X),)

    assert probabilities.shape == (len(X), 2)

    assert np.isin(
        predictions,
        [0, 1]
    ).all()

    assert np.isfinite(probabilities).all()

    assert (

        (probabilities >= 0)

        &

        (probabilities <= 1)

    ).all()

    assert np.allclose(

        probabilities.sum(axis=1),

        1.0

    )

    assert np.array_equal(

        pipeline.classes_,

        [0, 1]

    )


def test_random_forest_reproducibility(
    customer_training_sample
):

    X, y = customer_training_sample

    pipeline_1 = build_advanced_model_pipeline(
        "random_forest"
    )

    pipeline_2 = build_advanced_model_pipeline(
        "random_forest"
    )

    pipeline_1.set_params(
        classifier__n_estimators=10
    )

    pipeline_2.set_params(
        classifier__n_estimators=10
    )

    pipeline_1.fit(X, y)

    pipeline_2.fit(X, y)

    assert np.allclose(

        pipeline_1.predict_proba(X),

        pipeline_2.predict_proba(X)

    )

@pytest.mark.parametrize(
    "model_name",
    ["gradient_boosting", "xgboost"]
)
def test_boosting_model_registration(model_name):

    assert model_name in ADVANCED_MODEL_NAMES

    assert MODEL_SCALING[model_name] is False


@pytest.mark.parametrize(
    "model_name, expected_type",
    [
        (
            "gradient_boosting",
            GradientBoostingClassifier
        ),
        (
            "xgboost",
            XGBClassifier
        )
    ]
)
def test_boosting_classifier_type(
    model_name,
    expected_type
):

    classifier = build_advanced_classifier(model_name)

    assert isinstance(classifier, expected_type)

@pytest.mark.parametrize(
    "model_name",
    ["gradient_boosting", "xgboost"]
)
def test_boosting_default_parameters(model_name):

    classifier = build_advanced_classifier(model_name)

    params = classifier.get_params()

    assert params["n_estimators"] == 200

    assert params["learning_rate"] == 0.05

    assert params["max_depth"] == 3

    assert params["random_state"] == RANDOM_STATE

@pytest.mark.parametrize(
    "model_name",
    ["gradient_boosting", "xgboost"]
)
def test_boosting_rejects_class_weight(model_name):

    with pytest.raises(ValueError):

        build_advanced_classifier(
            model_name=model_name,
            class_weight="balanced"
        )


@pytest.mark.parametrize(
    "model_name",
    ["gradient_boosting", "xgboost"]
)
@pytest.mark.parametrize(
    "feature_set",
    ["baseline", "enhanced"]
)
def test_boosting_pipeline_structure(
    model_name,
    feature_set
):

    pipeline = build_advanced_model_pipeline(
        model_name=model_name,
        feature_set=feature_set
    )

    assert isinstance(pipeline, Pipeline)

    assert list(pipeline.named_steps) == [
        "preprocessing",
        "classifier"
    ]

    cloned_pipeline = clone(pipeline)

    assert cloned_pipeline is not pipeline

    assert type(
        cloned_pipeline.named_steps["classifier"]
    ) is type(
        pipeline.named_steps["classifier"]
    )


@pytest.mark.parametrize(
    "model_name",
    ["gradient_boosting", "xgboost"]
)
@pytest.mark.parametrize(
    "feature_set",
    ["baseline", "enhanced"]
)
def test_boosting_fit_predict(
    model_name,
    feature_set,
    customer_training_sample
):

    X, y = customer_training_sample

    pipeline = build_advanced_model_pipeline(
        model_name=model_name,
        feature_set=feature_set
    )

    pipeline.set_params(
        classifier__n_estimators=10
    )

    pipeline.fit(X, y)

    predictions = pipeline.predict(X)

    probabilities = pipeline.predict_proba(X)


    assert predictions.shape == (len(X),)

    assert probabilities.shape == (len(X), 2)

    assert np.isin(predictions, [0, 1]).all()

    assert np.isfinite(probabilities).all()

    assert (
        (probabilities >= 0)
        & (probabilities <= 1)
    ).all()

    assert np.allclose(
        probabilities.sum(axis=1),
        1.0
    )


@pytest.mark.parametrize(
    "model_name",
    ["gradient_boosting", "xgboost"]
)
def test_boosting_reproducibility(
    model_name,
    customer_training_sample
):

    X, y = customer_training_sample

    pipeline = build_advanced_model_pipeline(
        model_name=model_name,
        feature_set="baseline"
    )

    pipeline.set_params(
        classifier__n_estimators=10
    )

    first_pipeline = clone(pipeline)

    second_pipeline = clone(pipeline)

    first_pipeline.fit(X, y)

    second_pipeline.fit(X, y)

    first_probabilities = first_pipeline.predict_proba(X)

    second_probabilities = second_pipeline.predict_proba(X)

    assert np.allclose(
        first_probabilities,
        second_probabilities
    )

def test_lightgbm_model_registration():

    assert "lightgbm" in ADVANCED_MODEL_NAMES

    assert MODEL_SCALING["lightgbm"] is False


def test_lightgbm_classifier_type():

    classifier = build_advanced_classifier(
        "lightgbm"
    )

    assert isinstance(
        classifier,
        LGBMClassifier
    )


def test_lightgbm_default_parameters():

    classifier = build_advanced_classifier(
        "lightgbm"
    )

    params = classifier.get_params()

    assert params["n_estimators"] == 200

    assert params["learning_rate"] == 0.05

    assert params["max_depth"] == 3

    assert params["num_leaves"] == 8

    assert params["min_child_samples"] == 20

    assert params["random_state"] == RANDOM_STATE

    assert params["n_jobs"] == 1


@pytest.mark.parametrize(
    "class_weight",
    [
        None,
        "balanced",
        {0: 1.0, 1: 2.0}
    ]
)
def test_lightgbm_class_weight(class_weight):

    classifier = build_advanced_classifier(
        model_name="lightgbm",
        class_weight=class_weight
    )

    assert classifier.get_params()["class_weight"] == (
        class_weight
    )


@pytest.mark.parametrize(
    "feature_set",
    ["baseline", "enhanced"]
)
def test_lightgbm_pipeline_structure(feature_set):

    pipeline = build_advanced_model_pipeline(
        model_name="lightgbm",
        feature_set=feature_set
    )

    assert isinstance(pipeline, Pipeline)

    assert list(pipeline.named_steps) == [
        "preprocessing",
        "classifier"
    ]

    cloned_pipeline = clone(pipeline)

    assert cloned_pipeline is not pipeline

    assert isinstance(
        cloned_pipeline.named_steps["classifier"],
        LGBMClassifier
    )


def test_lightgbm_balanced_pipeline():

    pipeline = build_advanced_model_pipeline(
        model_name="lightgbm",
        feature_set="baseline",
        class_weight="balanced"
    )

    assert pipeline.get_params()[
        "classifier__class_weight"
    ] == "balanced"


@pytest.mark.parametrize(
    "feature_set, class_weight",
    [
        ("baseline", None),
        ("baseline", "balanced"),
        ("enhanced", None)
    ]
)
def test_lightgbm_fit_predict(
    feature_set,
    class_weight,
    customer_training_sample
):

    X, y = customer_training_sample

    pipeline = build_advanced_model_pipeline(
        model_name="lightgbm",
        feature_set=feature_set,
        class_weight=class_weight
    )

    pipeline.set_params(
        classifier__n_estimators=10
    )

    pipeline.fit(X, y)

    predictions = pipeline.predict(X)

    probabilities = pipeline.predict_proba(X)


    assert predictions.shape == (len(X),)

    assert probabilities.shape == (len(X), 2)

    assert np.isin(predictions, [0, 1]).all()

    assert np.isfinite(probabilities).all()

    assert (
        (probabilities >= 0)
        & (probabilities <= 1)
    ).all()

    assert np.allclose(
        probabilities.sum(axis=1),
        1.0
    )


def test_lightgbm_reproducibility(
    customer_training_sample
):

    X, y = customer_training_sample

    pipeline = build_advanced_model_pipeline(
        model_name="lightgbm",
        feature_set="baseline"
    )

    pipeline.set_params(
        classifier__n_estimators=10
    )

    first_pipeline = clone(pipeline)

    second_pipeline = clone(pipeline)

    first_pipeline.fit(X, y)

    second_pipeline.fit(X, y)


    first_probabilities = first_pipeline.predict_proba(X)

    second_probabilities = second_pipeline.predict_proba(X)


    assert np.allclose(
        first_probabilities,
        second_probabilities
    )


