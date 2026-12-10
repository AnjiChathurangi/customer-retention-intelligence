
"""Domain-specific customer feature engineering."""

import numpy as np
import pandas as pd

from sklearn.base import (
    BaseEstimator,
    TransformerMixin
)

from sklearn.utils.validation import check_is_fitted

from src.preprocessing import RAW_FEATURES


SERVICE_FEATURES = [
    "PhoneService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies"
]


ENGINEERED_FEATURES = [
    "HasInternetService",
    "HasTechSupport",
    "TotalServices",
    "IsAutomaticPayment",
    "TenureGroup",
    "AverageMonthlySpend",
    "ChargeDifference"
]


TENURE_BINS = [
    -1,
    6,
    12,
    24,
    48,
    np.inf
]


TENURE_LABELS = [
    "0-6 months",
    "7-12 months",
    "13-24 months",
    "25-48 months",
    "49+ months"
]


class CustomerFeatureEngineer(
    TransformerMixin, 
    BaseEstimator
):
    """Generate domain-specific customer features."""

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

        X["HasInternetService"] = (
            X["InternetService"]
            .isin(["DSL", "Fiber optic"])
            .astype(int)
        )

        X["HasTechSupport"] = (
            X["TechSupport"] == "Yes"
        ).astype(int)

        X["TotalServices"] = (
            X[SERVICE_FEATURES]
            .eq("Yes")
            .sum(axis=1)
            + X["HasInternetService"]
        )

        X["IsAutomaticPayment"] = (
            X["PaymentMethod"]
            .isin([
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ])
            .astype(int)
        )

        X["TenureGroup"] = pd.cut(
            X["tenure"],
            bins=TENURE_BINS,
            labels=TENURE_LABELS
        ).astype("string")

        positive_tenure = X["tenure"].where(
            X["tenure"] > 0
        )

        X["AverageMonthlySpend"] = (
            X["TotalCharges"]
            .div(positive_tenure)
            .fillna(X["MonthlyCharges"])
        )

        X["ChargeDifference"] = (
            X["TotalCharges"]
            - (
                X["tenure"]
                * X["MonthlyCharges"]
            )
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
            RAW_FEATURES + ENGINEERED_FEATURES,
            dtype=object
        )
