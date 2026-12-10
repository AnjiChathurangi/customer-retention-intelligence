
"""Reusable customer data preprocessing components."""

import numpy as np
import pandas as pd

from sklearn.base import (
    BaseEstimator,
    TransformerMixin
)

from src.data_validation import (
    EXPECTED_COLUMNS,
    IDENTIFIER_COLUMN,
    TARGET_COLUMN
)

from src.feature_config import (
    BASELINE_CATEGORICAL_FEATURES
)

from sklearn.utils.validation import check_is_fitted


RAW_FEATURES = [
    column
    for column in EXPECTED_COLUMNS
    if column not in [
        IDENTIFIER_COLUMN,
        TARGET_COLUMN
    ]
]


class CustomerDataCleaner(
    TransformerMixin, 
    BaseEstimator
):
    """Clean raw customer predictors."""

    def _validate_columns(self, X):

        if not isinstance(X, pd.DataFrame):
            raise TypeError(
                "Input must be a pandas DataFrame."
            )

        if X.columns.duplicated().any():
            raise ValueError(
                "Duplicate feature columns detected."
            )

        missing_columns = sorted(
            set(RAW_FEATURES) - set(X.columns)
        )

        unexpected_columns = sorted(
            set(X.columns) - set(RAW_FEATURES)
        )

        if missing_columns or unexpected_columns:
            raise ValueError(
                f"Missing features: {missing_columns}; "
                f"Unexpected features: {unexpected_columns}"
            )

    def fit(self, X, y=None):

        self._validate_columns(X)

        self.feature_names_in_ = np.asarray(
            X.columns,
            dtype=object
        )

        self.n_features_in_ = X.shape[1]

        return self

    def transform(self, X):

        check_is_fitted(
            self,
            attributes=[
                "feature_names_in_",
                "n_features_in_"
            ]
        )

        self._validate_columns(X)

        X = X.loc[:, RAW_FEATURES].copy()

        numerical_columns = [
            "tenure",
            "MonthlyCharges",
            "TotalCharges"
        ]

        for column in numerical_columns:

            X[column] = pd.to_numeric(
                X[column],
                errors="raise"
            ) if column != "TotalCharges" else (
                pd.to_numeric(
                    X[column].replace(
                        r"^\s*$",
                        np.nan,
                        regex=True
                    ),
                    errors="raise"
                )
            )

        zero_tenure_missing_charges = (
            (X["tenure"] == 0)
            & X["TotalCharges"].isna()
        )

        X.loc[
            zero_tenure_missing_charges,
            "TotalCharges"
        ] = 0.0

        for column in numerical_columns:

            invalid_values = (
                X[column].notna()
                & ~np.isfinite(X[column])
            )

            if invalid_values.any():
                raise ValueError(
                    f"Non-finite values in {column}."
                )

            if (X[column] < 0).any():
                raise ValueError(
                    f"Negative values in {column}."
                )

        if X[["tenure", "MonthlyCharges"]].isna().any().any():
            raise ValueError(
                "Missing tenure or monthly charges."
            )

        if (X["tenure"] % 1 != 0).any():
            raise ValueError(
                "Tenure must contain whole months."
            )

        if X["TotalCharges"].isna().any():
            raise ValueError(
                "Unexpected missing TotalCharges values."
            )

        X["SeniorCitizen"] = pd.to_numeric(
            X["SeniorCitizen"],
            errors="raise"
        )

        if not X["SeniorCitizen"].isin([0, 1]).all():

            raise ValueError(
                "SeniorCitizen must contain only 0 or 1."
            )

        X["SeniorCitizen"] = (
            X["SeniorCitizen"].astype(int)
        )

        for column in BASELINE_CATEGORICAL_FEATURES:

            if X[column].isna().any():

                raise ValueError(
                    f"Missing categorical values in {column}."
                )

            valid_strings = X[column].map(
                lambda value: (
                    isinstance(value, str)
                    and bool(value.strip())
                )
            )

            if not valid_strings.all():

                raise ValueError(
                    f"Invalid categorical values in {column}."
                )


        return X


    def get_feature_names_out(
            self,
            input_features=None
    ):
        check_is_fitted(
            self,
            attributes=["feature_names_in_"]
        )

        if input_features is not None:

            if not np.array_equal(
                np.asarray(
                    input_features,
                    dtype=object
                ),
                self.feature_names_in_
            ):
                raise ValueError(
                    "Input feature names do not match "
                    "the fitted feature names."
                )

        return np.asarray(
            RAW_FEATURES,
            dtype=object
        )
