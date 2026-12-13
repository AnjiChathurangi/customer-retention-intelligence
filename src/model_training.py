"""
Reusable model training utilities for the
Customer Retention Intelligence Platform.
"""

import pandas as pd

from src.model_config import (
    TRAIN_DATA_PATH,
    TARGET_COLUMN,
    ID_COLUMN,
    TARGET_MAPPING
)

from src.preprocessing import RAW_FEATURES

from sklearn.pipeline import Pipeline

from sklearn.base import clone

from src.preprocessing_pipeline import (
    build_preprocessing_pipeline
)

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier
)

from xgboost import XGBClassifier

from lightgbm import LGBMClassifier

from src.model_config import (
    RANDOM_STATE,
    BASELINE_MODEL_NAMES,
    ADVANCED_MODEL_NAMES,
    MODEL_SCALING
)

def load_training_data():
    """
    Load the training partition.

    Returns
    -------
    pd.DataFrame
        Raw training dataset.
    """

    if not TRAIN_DATA_PATH.exists():

        raise FileNotFoundError(
            f"Training dataset not found: {TRAIN_DATA_PATH}"
        )

    return pd.read_csv(TRAIN_DATA_PATH)


def prepare_training_data(df):
    """
    Separate raw predictor features and encode
    the customer churn target.

    Parameters
    ----------
    df : pd.DataFrame
        Raw customer training dataset.

    Returns
    -------
    X : pd.DataFrame
        Raw customer predictor features.

    y : pd.Series
        Binary encoded churn target.
    """

    if not isinstance(df, pd.DataFrame):

        raise TypeError(
            "Input must be a pandas DataFrame."
        )

    if df.empty:

        raise ValueError(
            "Training dataset cannot be empty."
        )

    if df.columns.duplicated().any():

        raise ValueError(
            "Duplicate columns detected."
        )

    required_columns = [
        ID_COLUMN,
        TARGET_COLUMN,
        *RAW_FEATURES
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if df[TARGET_COLUMN].isna().any():

        raise ValueError(
            "Missing target values detected."
        )

    invalid_targets = df.loc[
        ~df[TARGET_COLUMN].isin(TARGET_MAPPING),
        TARGET_COLUMN
    ].unique()

    if len(invalid_targets) > 0:

        raise ValueError(
            f"Invalid target values: {invalid_targets}"
        )

    X = df.loc[:, list(RAW_FEATURES)].copy()

    y = df[TARGET_COLUMN].map(
        TARGET_MAPPING
    ).astype("int64")

    if y.nunique() != 2:

        raise ValueError(
            "Training data must contain both target classes."
        )

    return X, y

def build_classification_pipeline(
    classifier,
    feature_set="baseline",
    scale_numerical=True
):
    """
    Build an unfitted classification pipeline
    containing preprocessing and a classifier.

    Parameters
    ----------
    classifier : estimator
        Scikit-learn compatible classifier.

    feature_set : str
        Either 'baseline' or 'enhanced'.

    scale_numerical : bool
        Whether numerical features should
        be standardized.

    Returns
    -------
    Pipeline
        Unfitted classification pipeline.
    """

    preprocessing_pipeline = (
        build_preprocessing_pipeline(
            feature_set=feature_set,
            scale_numerical=scale_numerical
        )
    )

    classification_pipeline = Pipeline(

        steps=[

            (
                "preprocessing",
                preprocessing_pipeline
            ),

            (
                "classifier",
                clone(classifier)
            )

        ]

    )

    return classification_pipeline

def build_baseline_classifier(
    model_name,
    class_weight=None
):
    """
    Create an unfitted baseline classifier.

    Parameters
    ----------
    model_name : str
        Supported baseline model identifier.

    class_weight : None, str or dict
        Optional class weighting configuration.

    Returns
    -------
    estimator
        Unfitted classification estimator.
    """

    if model_name == "dummy":

        if class_weight is not None:

            raise ValueError(
                "DummyClassifier does not support "
                "class_weight."
            )

        return DummyClassifier(

            strategy="most_frequent",

            random_state=RANDOM_STATE

        )

    elif model_name == "logistic_regression":

        return LogisticRegression(

            C=1.0,

            solver="lbfgs",

            max_iter=1000,

            class_weight=class_weight,

            random_state=RANDOM_STATE

        )

    elif model_name == "decision_tree":

        return DecisionTreeClassifier(

            criterion="gini",

            max_depth=None,

            min_samples_split=2,

            min_samples_leaf=1,

            class_weight=class_weight,

            random_state=RANDOM_STATE

        )

    else:

        raise ValueError(

            f"Unsupported baseline model: {model_name}. "

            f"Supported models: {BASELINE_MODEL_NAMES}"

        )

def build_baseline_model_pipeline(
    model_name,
    feature_set="baseline",
    class_weight=None
):
    """
    Build a complete baseline classification
    pipeline with model-specific preprocessing.
    """

    classifier = build_baseline_classifier(

        model_name=model_name,

        class_weight=class_weight

    )

    scale_numerical = MODEL_SCALING[
        model_name
    ]

    return build_classification_pipeline(

        classifier=classifier,

        feature_set=feature_set,

        scale_numerical=scale_numerical

    )

def build_advanced_classifier(
    model_name,
    class_weight=None
):
    """
    Create an unfitted advanced classifier.

    Parameters
    ----------
    model_name : str
        Supported advanced model identifier.

    class_weight : None, str or dict
        Optional class weighting configuration
        for supported classifiers.

    Returns
    -------
    estimator
        Unfitted classification estimator.
    """

    if model_name == "random_forest":

        return RandomForestClassifier(

            n_estimators=200,
            criterion="gini",
            max_depth=None,
            min_samples_split=2,
            min_samples_leaf=1,
            max_features="sqrt",
            bootstrap=True,
            class_weight=class_weight,
            random_state=RANDOM_STATE,
            n_jobs=1
        )
    elif model_name == "gradient_boosting":

        if class_weight is not None:
            raise ValueError(
                "Gradient Boosting does not support "
                "the class_weight constructor parameter."
            )

        return GradientBoostingClassifier(
            loss="log_loss",
            learning_rate=0.05,
            n_estimators=200,
            subsample=1.0,
            max_depth=3,
            min_samples_split=2,
            min_samples_leaf=1,
            random_state=RANDOM_STATE
        )

    elif model_name == "xgboost":
        if class_weight is not None:
            raise ValueError(
                "XGBoost uses scale_pos_weight "
                "instead of class_weight."
            )

        return XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            n_estimators=200,
            learning_rate=0.05,
            max_depth=3,
            min_child_weight=1,
            subsample=1.0,
            colsample_bytree=1.0,
            gamma=0,
            reg_alpha=0,
            reg_lambda=1,
            scale_pos_weight=1,
            tree_method="hist",
            random_state=RANDOM_STATE,
            n_jobs=1,
            verbosity=0
        )

    elif model_name == "lightgbm":

        return LGBMClassifier(
            objective="binary",
            boosting_type="gbdt",
            n_estimators=200,
            learning_rate=0.05,
            max_depth=3,
            num_leaves=8,
            min_child_samples=20,
            subsample=1.0,
            colsample_bytree=1.0,
            reg_alpha=0.0,
            reg_lambda=1.0,
            class_weight=class_weight,
            random_state=RANDOM_STATE,
            n_jobs=1,
            deterministic=True,
            force_col_wise=True,
            verbosity=-1
        )

    else:

        raise ValueError(

            f"Unsupported advanced model: {model_name}. "

            f"Supported models: {ADVANCED_MODEL_NAMES}"
        )
    

def build_advanced_model_pipeline(
    model_name,
    feature_set="baseline",
    class_weight=None
):
    """
    Build a complete advanced classification
    pipeline with model-specific preprocessing.

    Parameters
    ----------
    model_name : str
        Supported advanced model identifier.

    feature_set : str
        Either 'baseline' or 'enhanced'.

    class_weight : None, str or dict
        Optional class weighting configuration.

    Returns
    -------
    Pipeline
        Unfitted classification pipeline.
    """

    classifier = build_advanced_classifier(

        model_name=model_name,

        class_weight=class_weight

    )

    scale_numerical = MODEL_SCALING[
        model_name
    ]

    return build_classification_pipeline(

        classifier=classifier,

        feature_set=feature_set,

        scale_numerical=scale_numerical

    )