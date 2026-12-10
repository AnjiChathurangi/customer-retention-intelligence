"""
Reusable preprocessing pipelines for the
Customer Retention Intelligence Platform.

Supports baseline and enhanced customer feature sets.
"""

import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler
)

from src.preprocessing import CustomerDataCleaner

from src.feature_engineering import CustomerFeatureEngineer

from src.feature_config import (
    BASELINE_CATEGORICAL_FEATURES,
    BASELINE_NUMERICAL_FEATURES,
    BASELINE_BINARY_FEATURES,
    ENHANCED_CATEGORICAL_FEATURES,
    ENHANCED_NUMERICAL_FEATURES,
    ENHANCED_BINARY_FEATURES
)


def build_column_transformer(
    feature_set="baseline",
    scale_numerical=True
):
    """
    Create an unfitted ColumnTransformer for the
    selected customer feature set.

    Parameters
    ----------
    feature_set : str
        Either 'baseline' or 'enhanced'.

    scale_numerical : bool
        Whether numerical features should be standardized.

    Returns
    -------
    ColumnTransformer
        Unfitted column preprocessing transformer.
    """

    if feature_set == "baseline":

        categorical_features = (
            BASELINE_CATEGORICAL_FEATURES
        )

        numerical_features = (
            BASELINE_NUMERICAL_FEATURES
        )

        binary_features = (
            BASELINE_BINARY_FEATURES
        )

    elif feature_set == "enhanced":

        categorical_features = (
            ENHANCED_CATEGORICAL_FEATURES
        )

        numerical_features = (
            ENHANCED_NUMERICAL_FEATURES
        )

        binary_features = (
            ENHANCED_BINARY_FEATURES
        )

    else:

        raise ValueError(
            "feature_set must be "
            "'baseline' or 'enhanced'."
        )

    numerical_transformer = (
        StandardScaler()
        if scale_numerical
        else "passthrough"
    )

    categorical_transformer = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False,
        drop=None,
        dtype=np.float64
    )

    column_transformer = ColumnTransformer(

        transformers=[

            (
                "numerical",
                numerical_transformer,
                numerical_features
            ),

            (
                "categorical",
                categorical_transformer,
                categorical_features
            ),

            (
                "binary",
                "passthrough",
                binary_features
            )
        ],

        remainder="drop",

        verbose_feature_names_out=False
    )

    return column_transformer


def build_preprocessing_pipeline(
    feature_set="baseline",
    scale_numerical=True
):
    """
    Build an unfitted customer preprocessing pipeline.

    Parameters
    ----------
    feature_set : str
        Either 'baseline' or 'enhanced'.

    scale_numerical : bool
        Whether numerical features should be standardized.

    Returns
    -------
    Pipeline
        Unfitted customer preprocessing pipeline.
    """

    column_transformer = build_column_transformer(
        feature_set=feature_set,
        scale_numerical=scale_numerical
    )

    steps = [
        ("cleaner", CustomerDataCleaner())
    ]

    if feature_set == "enhanced":

        steps.append(
            (
                "feature_engineer",
                CustomerFeatureEngineer()
            )
        )

    steps.append(
        (
            "column_transformer",
            column_transformer
        )
    )

    return Pipeline(steps=steps)