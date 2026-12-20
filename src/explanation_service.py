import hashlib
import json

from pathlib import Path

import numpy as np
import pandas as pd
import shap

from scipy.special import expit

from src.prediction import ChurnPredictor

from src.preprocessing import RAW_FEATURES

from src.feature_engineering import (
    ENGINEERED_FEATURES
)

from src.model_config import (
    EXPLANATION_BACKGROUND_PATH,
    EXPLANATION_TOP_N,
    EXPLANATION_PROBABILITY_TOLERANCE
)

from src.model_explainability import (
    extract_fitted_model_components,
    transform_explanation_data,
    build_tree_explainer,
    generate_tree_explanations,
    convert_to_calibrated_log_odds,
    validate_calibrated_explanations,
    build_feature_group_mapping,
    aggregate_shap_contributions
)

from src.business_explanations import (
    build_business_explanation
)

class ChurnExplainer:
    """
    Reusable production explanation service
    for the customer churn model.
    """

    def __init__(

        self,

        predictor=None,

        background_path=EXPLANATION_BACKGROUND_PATH,

        explanation_method="interventional"
    ):
        if explanation_method not in {
            "interventional",
            "tree_path_dependent",
        }:

            raise ValueError(
                "Unsupported explanation method."
            )

        self.explanation_method = explanation_method

        self.explanation_version = (
            "1.1.0"
            if explanation_method == "tree_path_dependent"
            else "1.0.0"
        )

        self.predictor = (

            predictor

            if predictor is not None

            else ChurnPredictor()
        )

        self.background_path = Path(
            background_path
        )

        self.background_metadata_path = (

            self.background_path.with_suffix(".json")
        )

        self.preprocessor, self.classifier = (

            extract_fitted_model_components(

                self.predictor.model
            )
        )

        self.feature_names = list(

            self.preprocessor.get_feature_names_out()
        )

        self.background_data = (
            self._load_background()

            if self.explanation_method == "interventional"

            else None
        )

        self.feature_mapping = (

            build_feature_group_mapping(

                transformed_feature_names=(
                    self.feature_names
                ),

                original_feature_names=(

                    list(RAW_FEATURES)

                    + list(ENGINEERED_FEATURES)
                )
            )
        )

        if self.explanation_method == "interventional":

            self.tree_explainer = build_tree_explainer(

                classifier=self.classifier,

                background_data=self.background_data,
            )

        else:

            self.tree_explainer = shap.TreeExplainer(

                model=self.classifier,

                feature_perturbation="tree_path_dependent",

                model_output="raw",

            )


    def _load_background(self):

        if not self.background_path.is_file():

            raise FileNotFoundError(
                "Explanation background not found."
            )

        if not self.background_metadata_path.is_file():

            raise FileNotFoundError(
                "Explanation background metadata not found."
            )

        with self.background_metadata_path.open(

            "r",

            encoding="utf-8"

        ) as file:

            metadata = json.load(file)

        if metadata["model_sha256"] != (

            self.predictor.metadata["model_sha256"]
        ):

            raise ValueError(
                "Background belongs to a different model."
            )

        if metadata["model_version"] != (

            self.predictor.model_version
        ):

            raise ValueError(
                "Background model version mismatch."
            )

        if metadata["shap_version"] != shap.__version__:

            raise RuntimeError(
                "Incompatible SHAP version."
            )

        actual_hash = hashlib.sha256(

            self.background_path.read_bytes()

        ).hexdigest()

        if actual_hash != metadata["background_sha256"]:

            raise ValueError(
                "Background integrity check failed."
            )

        background = pd.read_csv(

            self.background_path
        )

        if background.empty:

            raise ValueError(
                "Background cannot be empty."
            )

        if len(background) != metadata["background_records"]:

            raise ValueError(
                "Background record count mismatch."
            )

        if background.columns.tolist() != self.feature_names:

            raise ValueError(
                "Background feature schema mismatch."
            )

        if metadata["transformed_feature_names"] != (

            self.feature_names
        ):

            raise ValueError(
                "Background metadata schema mismatch."
            )

        if not np.isfinite(

            background.to_numpy(dtype=float)

        ).all():

            raise ValueError(
                "Invalid background values."
            )

        return background


    def explain_batch(

        self,

        customer_data,

        top_n=EXPLANATION_TOP_N
    ):

        predictions = self.predictor.predict_batch(

            customer_data
        )

        transformed_data = transform_explanation_data(

            self.preprocessor,

            customer_data
        )

        raw_explanations = generate_tree_explanations(

            self.tree_explainer,

            transformed_data
        )

        calibrated_explanations = (

            convert_to_calibrated_log_odds(

                raw_explanations,

                self.predictor.model
            )
        )

        validation = validate_calibrated_explanations(

            explanations=calibrated_explanations,

            production_probabilities=(

                predictions[
                    "churn_probability"
                ].to_numpy()
            ),

            tolerance=(
                EXPLANATION_PROBABILITY_TOLERANCE
            )
        )

        calibrated_shap_df = pd.DataFrame(

            calibrated_explanations.values,

            columns=self.feature_names,

            index=customer_data.index
        )

        grouped_contributions = (

            aggregate_shap_contributions(

                calibrated_shap_df,

                self.feature_mapping
            )
        )

        cleaned_features = (

            self.preprocessor

            .named_steps["cleaner"]

            .transform(customer_data)
        )

        business_features = (

            self.preprocessor

            .named_steps["feature_engineer"]

            .transform(cleaned_features)
        )

        results = []

        for position in range(len(customer_data)):

            prediction = predictions.iloc[position]

            business_explanation = (

                build_business_explanation(

                    customer_features=(
                        business_features.iloc[position]
                    ),

                    contributions=(
                        grouped_contributions.iloc[position]
                    ),

                    top_n=top_n
                )
            )

            base_log_odds = float(

                calibrated_explanations.base_values[
                    position
                ]
            )

            results.append({

                "churn_probability": float(
                    prediction["churn_probability"]
                ),

                "predicted_churn": int(
                    prediction["predicted_churn"]
                ),

                "prediction_label": str(
                    prediction["prediction_label"]
                ),

                "classification_threshold": float(
                    prediction["classification_threshold"]
                ),

                "model_version": str(
                    prediction["model_version"]
                ),

                "explanation_method": self.explanation_method,

                "explanation_version": self.explanation_version,

                "reference_log_odds": base_log_odds,

                "reference_probability_from_log_odds": (
                    float(expit(base_log_odds))
                ),

                "calibrated_log_odds": float(

                    validation.iloc[position][
                        "reconstructed_log_odds"
                    ]
                ),

                "reconstruction_error": float(

                    validation.iloc[position][
                        "absolute_error"
                    ]
                ),

                "all_feature_contributions": {

                    feature: float(value)

                    for feature, value in (

                        grouped_contributions

                        .iloc[position]

                        .items()
                    )
                },

                **business_explanation
            })

        return results


    def explain_customer(

        self,

        customer,

        top_n=EXPLANATION_TOP_N
    ):

        if not isinstance(customer, dict):

            raise TypeError(
                "Customer must be provided as a dictionary."
            )

        customer_df = pd.DataFrame(
            [customer]
        )

        return self.explain_batch(

            customer_data=customer_df,

            top_n=top_n

        )[0]


