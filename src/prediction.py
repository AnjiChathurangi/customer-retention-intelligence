import hashlib
import json

from pathlib import Path
from importlib.metadata import version

import joblib
import numpy as np
import pandas as pd

from sklearn.utils.validation import check_is_fitted

from src.model_config import (
    FINAL_MODEL_PATH,
    FINAL_METADATA_PATH
)

from src.preprocessing import RAW_FEATURES

class ChurnPredictor:
    """
    Reusable inference service for the trained
    customer churn prediction model.
    """

    def __init__(
        self,
        model_path=FINAL_MODEL_PATH,
        metadata_path=FINAL_METADATA_PATH
    ):

        self.model_path = Path(model_path)

        self.metadata_path = Path(metadata_path)

        self.metadata = self._load_metadata()

        self._validate_metadata()

        self._validate_model_integrity()

        self.model = self._load_model()

        self.threshold = float(
            self.metadata["classification_threshold"]
        )

        self.model_version = (
            self.metadata["model_version"]
        )

        self.feature_names = list(
            self.metadata["raw_feature_names"]
        )

    def _load_metadata(self):

        if not self.metadata_path.is_file():

            raise FileNotFoundError(
                f"Model metadata not found: "
                f"{self.metadata_path}"
            )

        with self.metadata_path.open(
            "r",
            encoding="utf-8"
        ) as file:

            metadata = json.load(file)

        return metadata

    def _validate_metadata(self):

        required_fields = {

            "model_name",
            "model_version",
            "classification_threshold",
            "raw_feature_names",
            "raw_feature_count",
            "model_sha256",
            "software_versions"
        }

        if not isinstance(self.metadata, dict):

            raise ValueError(
                "Model metadata must be a dictionary."
            )

        missing_fields = (
            required_fields
            - set(self.metadata)
        )

        if missing_fields:

            raise ValueError(
                f"Missing metadata fields: "
                f"{sorted(missing_fields)}"
            )

        threshold = float(
            self.metadata["classification_threshold"]
        )

        if not 0 <= threshold <= 1:

            raise ValueError(
                "Invalid classification threshold."
            )

        feature_names = self.metadata[
            "raw_feature_names"
        ]

        if feature_names != list(RAW_FEATURES):

            raise ValueError(
                "Model feature schema does not match "
                "the application feature schema."
            )

        if self.metadata["raw_feature_count"] != len(
            feature_names
        ):

            raise ValueError(
                "Invalid raw feature count."
            )

        saved_versions = self.metadata[
            "software_versions"
        ]

        for package in [
            "scikit-learn",
            "numpy",
            "pandas",
            "joblib"
        ]:

            saved_version = saved_versions.get(
                package
            )

            current_version = version(package)

            if saved_version != current_version:

                raise RuntimeError(
                    f"Incompatible {package} version. "
                    f"Expected {saved_version}, "
                    f"found {current_version}."
                )


    def _validate_model_integrity(self):

        if not self.model_path.is_file():

            raise FileNotFoundError(
                f"Model artifact not found: "
                f"{self.model_path}"
            )

        actual_hash = hashlib.sha256(
            self.model_path.read_bytes()
        ).hexdigest()

        expected_hash = self.metadata[
            "model_sha256"
        ]

        if actual_hash != expected_hash:

            raise ValueError(
                "Model artifact integrity check failed."
            )

    def _load_model(self):

        model = joblib.load(
            self.model_path
        )

        check_is_fitted(model)

        if not hasattr(model, "predict_proba"):

            raise TypeError(
                "Loaded model does not support "
                "probability predictions."
            )

        if not np.array_equal(
            model.classes_,
            [0, 1]
        ):

            raise ValueError(
                "Unexpected model classes."
            )

        return model


    def _validate_input(self, customer_data):

        if not isinstance(
            customer_data,
            pd.DataFrame
        ):

            raise TypeError(
                "Customer data must be a pandas DataFrame."
            )

        if customer_data.empty:

            raise ValueError(
                "Customer data cannot be empty."
            )

        if customer_data.columns.duplicated().any():

            raise ValueError(
                "Duplicate input columns detected."
            )

        expected_features = set(
            self.feature_names
        )

        actual_features = set(
            customer_data.columns
        )

        missing_features = (
            expected_features - actual_features
        )

        unexpected_features = (
            actual_features - expected_features
        )

        if missing_features:

            raise ValueError(
                f"Missing features: "
                f"{sorted(missing_features)}"
            )

        if unexpected_features:

            raise ValueError(
                f"Unexpected features: "
                f"{sorted(unexpected_features)}"
            )

        return customer_data.loc[
            :,
            self.feature_names
        ].copy()


    def predict_probabilities(
        self,
        customer_data
    ):

        validated_data = self._validate_input(
            customer_data
        )

        probabilities = (
            self.model.predict_proba(
                validated_data
            )[:, 1]
        )

        if not np.isfinite(probabilities).all():

            raise ValueError(
                "Non-finite probabilities detected."
            )

        if not (
            (probabilities >= 0)
            &
            (probabilities <= 1)
        ).all():

            raise ValueError(
                "Invalid probability values detected."
            )

        return probabilities

    def predict_batch(
        self,
        customer_data
    ):

        probabilities = (
            self.predict_probabilities(
                customer_data
            )
        )

        predictions = (
            probabilities >= self.threshold
        ).astype(int)

        results = pd.DataFrame({

            "churn_probability":
                probabilities,

            "predicted_churn":
                predictions,

            "prediction_label":
                np.where(
                    predictions == 1,
                    "Churn",
                    "No Churn"
                ),

            "classification_threshold":
                self.threshold,

            "model_version":
                self.model_version

        }, index=customer_data.index)

        return results

    def predict_customer(
        self,
        customer
    ):

        if not isinstance(customer, dict):

            raise TypeError(
                "Customer must be provided "
                "as a dictionary."
            )

        customer_df = pd.DataFrame(
            [customer]
        )

        result = self.predict_batch(
            customer_df
        ).iloc[0]

        return {

            "churn_probability":
                float(result["churn_probability"]),

            "predicted_churn":
                int(result["predicted_churn"]),

            "prediction_label":
                str(result["prediction_label"]),

            "classification_threshold":
                float(
                    result["classification_threshold"]
                ),

            "model_version":
                str(result["model_version"])
        }

    def predict_customer(
        self,
        customer
    ):

        if not isinstance(customer, dict):

            raise TypeError(
                "Customer must be provided "
                "as a dictionary."
            )

        customer_df = pd.DataFrame(
            [customer]
        )

        result = self.predict_batch(
            customer_df
        ).iloc[0]

        return {

            "churn_probability":
                float(result["churn_probability"]),

            "predicted_churn":
                int(result["predicted_churn"]),

            "prediction_label":
                str(result["prediction_label"]),

            "classification_threshold":
                float(
                    result["classification_threshold"]
                ),

            "model_version":
                str(result["model_version"])
        }

    