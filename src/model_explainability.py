import numpy as np
import pandas as pd
import shap

from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from src.prediction import ChurnPredictor

def extract_fitted_model_components(production_model):
    """
    Extract the fitted preprocessing pipeline and
    Gradient Boosting classifier from the calibrated
    production model.
    """

    if not isinstance(
        production_model,
        CalibratedClassifierCV
    ):
        raise TypeError(
            "Expected a calibrated production model."
        )

    check_is_fitted(production_model)

    calibrated_classifiers = (
        production_model.calibrated_classifiers_
    )

    if len(calibrated_classifiers) != 1:
        raise ValueError(
            "Expected exactly one fitted calibrated classifier."
        )

    fitted_pipeline = (
        calibrated_classifiers[0].estimator
    )

    if not isinstance(fitted_pipeline, Pipeline):
        raise TypeError(
            "Expected a fitted sklearn Pipeline."
        )

    required_steps = {
        "preprocessing",
        "classifier"
    }

    if not required_steps.issubset(
        fitted_pipeline.named_steps
    ):
        raise ValueError(
            "Required pipeline steps are missing."
        )

    preprocessor = (
        fitted_pipeline.named_steps["preprocessing"]
    )

    classifier = (
        fitted_pipeline.named_steps["classifier"]
    )

    if not isinstance(
        classifier,
        GradientBoostingClassifier
    ):
        raise TypeError(
            "Expected a GradientBoostingClassifier."
        )

    check_is_fitted(classifier)

    return preprocessor, classifier

def transform_explanation_data(
    preprocessor,
    customer_data
):
    """
    Transform raw customer data and preserve
    transformed feature names and row indices.
    """

    if not isinstance(customer_data, pd.DataFrame):
        raise TypeError(
            "Customer data must be a pandas DataFrame."
        )

    if customer_data.empty:
        raise ValueError(
            "Customer data cannot be empty."
        )

    transformed_data = (
        preprocessor.transform(customer_data)
    )

    if hasattr(transformed_data, "toarray"):
        transformed_data = transformed_data.toarray()

    transformed_data = np.asarray(
        transformed_data,
        dtype=float
    )

    feature_names = (
        preprocessor.get_feature_names_out()
    )

    if transformed_data.ndim != 2:
        raise ValueError(
            "Expected two-dimensional transformed data."
        )

    if transformed_data.shape[1] != len(feature_names):
        raise ValueError(
            "Transformed feature names do not align."
        )

    if not np.isfinite(transformed_data).all():
        raise ValueError(
            "Non-finite transformed values detected."
        )

    return pd.DataFrame(
        transformed_data,
        columns=feature_names,
        index=customer_data.index
    )

def build_tree_explainer(
    classifier,
    background_data
):
    """
    Build a Tree SHAP explainer for the raw
    Gradient Boosting decision score.
    """

    if not isinstance(
        classifier,
        GradientBoostingClassifier
    ):
        raise TypeError(
            "Expected a GradientBoostingClassifier."
        )

    check_is_fitted(classifier)

    if not isinstance(background_data, pd.DataFrame):
        raise TypeError(
            "Background data must be a DataFrame."
        )

    if background_data.empty:
        raise ValueError(
            "Background data cannot be empty."
        )

    if background_data.shape[1] != classifier.n_features_in_:
        raise ValueError(
            "Background feature count does not match the model."
        )

    explainer = shap.TreeExplainer(

        model=classifier,

        data=background_data,

        feature_perturbation="interventional",

        model_output="raw"
    )

    return explainer

def generate_tree_explanations(
    explainer,
    transformed_data
):
    """
    Generate SHAP explanations for transformed
    customer records.
    """

    if not isinstance(transformed_data, pd.DataFrame):
        raise TypeError(
            "Transformed data must be a DataFrame."
        )

    if transformed_data.empty:
        raise ValueError(
            "Explanation data cannot be empty."
        )

    explanations = explainer(
        transformed_data,
        check_additivity=True
    )

    shap_values = np.asarray(
        explanations.values
    )

    if shap_values.shape != transformed_data.shape:
        raise ValueError(
            "SHAP values do not match input dimensions."
        )

    if not np.isfinite(shap_values).all():
        raise ValueError(
            "Non-finite SHAP values detected."
        )

    return explanations

def validate_shap_additivity(
    classifier,
    transformed_data,
    explanations,
    tolerance=1e-5
):
    """
    Verify that the SHAP contributions reconstruct
    the classifier's raw decision scores.
    """

    raw_scores = np.asarray(

        classifier.decision_function(
            transformed_data.to_numpy()
        )

    ).reshape(-1)

    shap_values = np.asarray(
        explanations.values
    )

    base_values = np.asarray(
        explanations.base_values
    ).reshape(-1)

    reconstructed_scores = (

        base_values

        + shap_values.sum(axis=1)
    )

    absolute_errors = np.abs(

        raw_scores

        - reconstructed_scores
    )

    validation_results = pd.DataFrame({

        "raw_model_score":
            raw_scores,

        "reconstructed_score":
            reconstructed_scores,

        "absolute_error":
            absolute_errors

    }, index=transformed_data.index)

    validation_results["passed"] = (
        validation_results["absolute_error"]
        <= tolerance
    )

    if not validation_results["passed"].all():
        raise ValueError(
            "SHAP additivity validation failed."
        )

    return validation_results

def calculate_global_shap_importance(
    shap_values_df
):
    """
    Calculate global feature importance using
    absolute SHAP contributions.
    """

    if not isinstance(shap_values_df, pd.DataFrame):
        raise TypeError(
            "SHAP values must be a DataFrame."
        )

    if shap_values_df.empty:
        raise ValueError(
            "SHAP values cannot be empty."
        )

    if shap_values_df.columns.duplicated().any():
        raise ValueError(
            "Duplicate feature names detected."
        )

    values = shap_values_df.to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError(
            "Invalid SHAP values detected."
        )

    importance = pd.DataFrame({

        "feature":
            shap_values_df.columns,

        "mean_absolute_shap":
            shap_values_df.abs().mean().to_numpy(),

        "mean_shap":
            shap_values_df.mean().to_numpy(),

        "shap_std":
            shap_values_df.std(ddof=0).to_numpy(),

        "maximum_absolute_shap":
            shap_values_df.abs().max().to_numpy()
    })

    total_importance = (
        importance["mean_absolute_shap"].sum()
    )

    if total_importance > 0:

        importance["importance_percentage"] = (

            importance["mean_absolute_shap"]

            / total_importance

            * 100
        )

    else:

        importance["importance_percentage"] = 0.0

    importance = importance.sort_values(

        "mean_absolute_shap",

        ascending=False

    ).reset_index(drop=True)

    importance.insert(

        0,

        "rank",

        np.arange(1, len(importance) + 1)
    )

    return importance

def build_feature_group_mapping(
    transformed_feature_names,
    original_feature_names
):
    """
    Map transformed features to their corresponding
    original or engineered predictor.
    """

    original_feature_names = sorted(

        original_feature_names,

        key=len,

        reverse=True
    )

    feature_mapping = {}

    for transformed_feature in transformed_feature_names:

        matches = [

            feature

            for feature in original_feature_names

            if (

                transformed_feature == feature

                or transformed_feature.startswith(
                    f"{feature}_"
                )
            )
        ]

        if not matches:
            raise ValueError(
                f"Unable to map feature: "
                f"{transformed_feature}"
            )

        feature_mapping[transformed_feature] = matches[0]

    return feature_mapping

def aggregate_shap_contributions(
    shap_values_df,
    feature_mapping
):
    """
    Aggregate signed SHAP contributions from
    encoded features into feature groups.
    """

    if set(shap_values_df.columns) != set(feature_mapping):
        raise ValueError(
            "Feature mapping does not match SHAP columns."
        )

    grouped_shap_values = {}

    for transformed_feature in shap_values_df.columns:

        group = feature_mapping[
            transformed_feature
        ]

        contribution = shap_values_df[
            transformed_feature
        ]

        if group not in grouped_shap_values:

            grouped_shap_values[group] = (
                contribution.copy()
            )

        else:

            grouped_shap_values[group] = (

                grouped_shap_values[group]

                + contribution
            )

    grouped_shap_df = pd.DataFrame(

        grouped_shap_values,

        index=shap_values_df.index
    )

    np.testing.assert_allclose(

        grouped_shap_df.sum(axis=1).to_numpy(),

        shap_values_df.sum(axis=1).to_numpy(),

        rtol=0,

        atol=1e-10
    )

    return grouped_shap_df

def summarize_categorical_feature_effects(
    raw_data,
    grouped_shap_values,
    probabilities,
    feature
):
    """
    Summarize grouped SHAP contributions
    for each category of a raw feature.
    """

    if feature not in raw_data.columns:
        raise ValueError(
            f"Unknown raw feature: {feature}"
        )

    if feature not in grouped_shap_values.columns:
        raise ValueError(
            f"Unknown SHAP feature group: {feature}"
        )

    if not raw_data.index.equals(
        grouped_shap_values.index
    ):
        raise ValueError(
            "Customer indices do not align."
        )

    probabilities = np.asarray(
        probabilities,
        dtype=float
    )

    if probabilities.shape != (len(raw_data),):
        raise ValueError(
            "Probability dimensions do not match."
        )

    if not np.isfinite(probabilities).all():
        raise ValueError(
            "Invalid probabilities."
        )

    if not (
        (probabilities >= 0)
        & (probabilities <= 1)
    ).all():
        raise ValueError(
            "Probabilities must be between 0 and 1."
        )

    analysis = pd.DataFrame({

        "category":
            raw_data[feature],

        "shap_contribution":
            grouped_shap_values[feature],

        "churn_probability":
            probabilities
    })

    summary = (

        analysis

        .groupby(
            "category",
            observed=True,
            dropna=False
        )

        .agg(

            customer_count=(
                "shap_contribution",
                "count"
            ),

            mean_shap=(
                "shap_contribution",
                "mean"
            ),

            mean_absolute_shap=(
                "shap_contribution",
                lambda values: values.abs().mean()
            ),

            mean_churn_probability=(
                "churn_probability",
                "mean"
            )
        )

        .reset_index()
    )

    summary.insert(
        0,
        "feature",
        feature
    )

    return summary.sort_values(

        "mean_shap",

        ascending=False

    ).reset_index(drop=True)


def convert_to_calibrated_log_odds(
    explanations,
    production_model
):
    """
    Convert raw Tree SHAP contributions into
    calibrated log-odds contributions for a single
    sigmoid-calibrated classifier.
    """

    if not isinstance(
        production_model,
        CalibratedClassifierCV
    ):
        raise TypeError(
            "Expected a calibrated classifier."
        )

    if production_model.method != "sigmoid":
        raise ValueError(
            "Sigmoid calibration is required."
        )

    extract_fitted_model_components(
        production_model
    )

    calibrators = (

        production_model

        .calibrated_classifiers_[0]

        .calibrators
    )

    if len(calibrators) != 1:
        raise ValueError(
            "Expected one binary sigmoid calibrator."
        )

    calibrator = calibrators[0]

    a = float(calibrator.a_)

    b = float(calibrator.b_)

    if not np.isfinite([a, b]).all():
        raise ValueError(
            "Invalid calibration parameters."
        )

    calibrated_values = (

        -a * np.asarray(
            explanations.values
        )
    )

    calibrated_base_values = (

        -a * np.asarray(
            explanations.base_values
        )

        - b
    )

    return shap.Explanation(

        values=calibrated_values,

        base_values=calibrated_base_values,

        data=explanations.data,

        feature_names=explanations.feature_names
    )


def validate_calibrated_explanations(
    explanations,
    production_probabilities,
    tolerance=1e-7
):
    """
    Reconstruct calibrated probabilities from
    additive calibrated log-odds contributions.
    """

    from scipy.special import expit

    values = np.asarray(
        explanations.values,
        dtype=float
    )

    base_values = np.asarray(
        explanations.base_values,
        dtype=float
    ).reshape(-1)

    probabilities = np.asarray(
        production_probabilities,
        dtype=float
    )

    if values.ndim != 2:
        raise ValueError(
            "Expected two-dimensional SHAP values."
        )

    if probabilities.shape != (values.shape[0],):
        raise ValueError(
            "Probability dimensions do not match."
        )

    if base_values.shape != (values.shape[0],):
        raise ValueError(
            "Base value dimensions do not match."
        )

    if not np.isfinite(values).all():
        raise ValueError(
            "Invalid SHAP contributions."
        )

    if not np.isfinite(base_values).all():
        raise ValueError(
            "Invalid SHAP base values."
        )

    if not np.isfinite(probabilities).all():
        raise ValueError(
            "Invalid production probabilities."
        )

    if not (
        (probabilities >= 0)
        & (probabilities <= 1)
    ).all():
        raise ValueError(
            "Invalid probability range."
        )

    reconstructed_log_odds = (

        base_values

        + values.sum(axis=1)
    )

    reconstructed_probabilities = expit(
        reconstructed_log_odds
    )

    absolute_errors = np.abs(

        probabilities

        - reconstructed_probabilities
    )

    results = pd.DataFrame({

        "production_probability":
            probabilities,

        "reconstructed_log_odds":
            reconstructed_log_odds,

        "reconstructed_probability":
            reconstructed_probabilities,

        "absolute_error":
            absolute_errors,

        "passed":
            absolute_errors <= tolerance
    })

    if not results["passed"].all():
        raise ValueError(
            "Calibrated explanation validation failed."
        )

    return results


def rank_customer_contributions(
    contributions,
    top_n=5
):
    """
    Identify the strongest positive and negative
    feature contributions for an individual customer.
    """

    if not isinstance(contributions, pd.Series):
        raise TypeError(
            "Contributions must be a pandas Series."
        )

    if contributions.empty:
        raise ValueError(
            "Contributions cannot be empty."
        )

    if not contributions.index.is_unique:
        raise ValueError(
            "Duplicate feature names detected."
        )

    if not isinstance(top_n, int) or top_n < 1:
        raise ValueError(
            "top_n must be a positive integer."
        )

    if not np.isfinite(
        contributions.to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "Invalid feature contributions."
        )

    positive = (

        contributions[
            contributions > 0
        ]

        .nlargest(top_n)
    )

    negative = (

        contributions[
            contributions < 0
        ]

        .nsmallest(top_n)
    )

    return {

        "risk_increasing":
            positive,

        "risk_decreasing":
            negative
    }

def build_probability_explainer(
    production_model,
    background_data
):
    """
    Build a model-agnostic SHAP explainer for
    calibrated churn probabilities.
    """

    from scipy.special import expit

    if production_model.method != "sigmoid":
        raise ValueError(
            "Sigmoid calibration is required."
        )

    _, classifier = extract_fitted_model_components(
        production_model
    )

    calibrator = (
        production_model
        .calibrated_classifiers_[0]
        .calibrators[0]
    )

    a = float(calibrator.a_)
    b = float(calibrator.b_)

    def predict_calibrated_probability(data):

        data = np.asarray(data, dtype=float)

        raw_scores = classifier.decision_function(
            data
        )

        return expit(
            -a * raw_scores - b
        )

    masker = shap.maskers.Independent(

        background_data,

        max_samples=len(background_data)
    )

    explainer = shap.Explainer(

        predict_calibrated_probability,

        masker,

        algorithm="permutation",

        feature_names=background_data.columns.tolist(),

        seed=42
    )

    return explainer

def validate_probability_shap(
    explanations,
    production_probabilities,
    tolerance=1e-7
):
    """
    Validate direct additive probability-space
    SHAP explanations.
    """

    values = np.asarray(
        explanations.values,
        dtype=float
    )

    base_values = np.asarray(
        explanations.base_values,
        dtype=float
    ).reshape(-1)

    probabilities = np.asarray(
        production_probabilities,
        dtype=float
    )

    if values.ndim != 2:
        raise ValueError(
            "Expected two-dimensional contributions."
        )

    if probabilities.shape != (values.shape[0],):
        raise ValueError(
            "Probability dimensions do not match."
        )

    if base_values.shape != probabilities.shape:
        raise ValueError(
            "Base value dimensions do not match."
        )

    if not np.isfinite(values).all():
        raise ValueError("Invalid SHAP contributions.")

    if not np.isfinite(base_values).all():
        raise ValueError("Invalid base values.")

    if not np.isfinite(probabilities).all():
        raise ValueError("Invalid probabilities.")

    if not (
        (probabilities >= 0)
        & (probabilities <= 1)
    ).all():
        raise ValueError("Invalid probability range.")

    reconstructed = (
        base_values + values.sum(axis=1)
    )

    errors = np.abs(
        probabilities - reconstructed
    )

    results = pd.DataFrame({

        "production_probability": probabilities,

        "reference_probability": base_values,

        "reconstructed_probability": reconstructed,

        "absolute_error": errors,

        "passed": errors <= tolerance
    })

    if not results["passed"].all():
        raise ValueError(
            "Probability SHAP reconstruction failed."
        )

    return results

