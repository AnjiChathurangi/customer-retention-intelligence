import numpy as np
import pandas as pd

from src.model_config import (
    EXPLANATION_TOP_N,
    EXPLANATION_CONTRIBUTION_TOLERANCE
)

FEATURE_DISPLAY_NAMES = {

    "gender": "Gender",
    "SeniorCitizen": "Senior citizen status",
    "Partner": "Partner status",
    "Dependents": "Dependent status",
    "tenure": "Customer tenure",
    "PhoneService": "Phone service",
    "MultipleLines": "Multiple phone lines",
    "InternetService": "Internet service",
    "OnlineSecurity": "Online security",
    "OnlineBackup": "Online backup",
    "DeviceProtection": "Device protection",
    "TechSupport": "Technical support",
    "StreamingTV": "TV streaming",
    "StreamingMovies": "Movie streaming",
    "Contract": "Contract type",
    "PaperlessBilling": "Paperless billing",
    "PaymentMethod": "Payment method",
    "MonthlyCharges": "Monthly charges",
    "TotalCharges": "Total charges",

    # Engineered features

    "TotalServices": "Total subscribed services",
    "IsAutomaticPayment": "Automatic payment",
    "HasInternetService": "Internet availability",
    "HasTechSupport": "Technical support availability",
    "TenureGroup": "Customer lifecycle group",
    "AverageMonthlySpend": "Average monthly spending",
    "ChargeDifference": "Charge difference"
}

RETENTION_ACTIONS = {

    "tenure":
        "Review customer onboarding and engagement.",

    "TenureGroup":
        "Review customer lifecycle engagement.",

    "Contract":
        "Evaluate suitable contract options and incentives.",

    "InternetService":
        "Review internet service quality and satisfaction.",

    "OnlineSecurity":
        "Assess customer security service requirements.",

    "TechSupport":
        "Review technical support requirements.",

    "HasTechSupport":
        "Review technical support availability.",

    "PaymentMethod":
        "Review payment experience and available options.",

    "IsAutomaticPayment":
        "Assess convenient payment options.",

    "MonthlyCharges":
        "Review pricing and subscription suitability.",

    "TotalCharges":
        "Review billing history and customer concerns.",

    "AverageMonthlySpend":
        "Review customer spending and plan suitability.",

    "ChargeDifference":
        "Investigate billing differences.",

    "PaperlessBilling":
        "Review billing communication preferences.",

    "OnlineBackup":
        "Assess backup service requirements.",

    "MultipleLines":
        "Review phone service requirements.",

    "TotalServices":
        "Review subscribed service packages.",

    "DeviceProtection":
        "Assess device protection requirements.",

    "StreamingTV":
        "Review entertainment package suitability.",

    "StreamingMovies":
        "Review entertainment package suitability.",

    "PhoneService":
        "Review phone service satisfaction.",

    "HasInternetService":
        "Review connectivity requirements."
}

def format_feature_value(feature, value):
    """
    Convert a customer feature value into
    a business-friendly string.
    """

    if pd.isna(value):
        return "Not available"

    if feature == "tenure":
        months = int(value)
        unit = "month" if months == 1 else "months"
        return f"{months} {unit}"

    if feature in {

        "SeniorCitizen",
        "IsAutomaticPayment",
        "HasInternetService",
        "HasTechSupport"

    }:
        return "Yes" if int(value) == 1 else "No"

    if feature in {

        "MonthlyCharges",
        "TotalCharges",
        "AverageMonthlySpend",
        "ChargeDifference"

    }:
        return f"{float(value):,.2f}"

    if isinstance(value, (float, np.floating)):
        return f"{value:.2f}"

    return str(value)

def build_business_explanation(
    customer_features,
    contributions,
    top_n=EXPLANATION_TOP_N
):
    """
    Convert grouped calibrated log-odds
    contributions into business-friendly records.
    """

    if not isinstance(customer_features, pd.Series):
        raise TypeError(
            "Customer features must be a pandas Series."
        )

    if not isinstance(contributions, pd.Series):
        raise TypeError(
            "Contributions must be a pandas Series."
        )

    if not contributions.index.is_unique:
        raise ValueError(
            "Duplicate contribution features detected."
        )

    if not isinstance(top_n, int) or top_n < 1:
        raise ValueError(
            "top_n must be a positive integer."
        )

    if not np.isfinite(
        contributions.to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "Invalid contributions detected."
        )

    missing_features = (
        set(contributions.index)
        - set(customer_features.index)
    )

    if missing_features:
        raise ValueError(
            f"Missing feature values: {missing_features}"
        )

    tolerance = EXPLANATION_CONTRIBUTION_TOLERANCE

    positive = contributions[
        contributions > tolerance
    ].nlargest(top_n)

    negative = contributions[
        contributions < -tolerance
    ].nsmallest(top_n)

    def build_records(values, direction):

        records = []

        for feature, contribution in values.items():

            records.append({

                "feature": feature,

                "display_name": (
                    FEATURE_DISPLAY_NAMES.get(
                        feature,
                        feature
                    )
                ),

                "feature_value": (
                    format_feature_value(
                        feature,
                        customer_features[feature]
                    )
                ),

                "contribution": float(contribution),

                "direction": direction,

                "suggested_action": (

                    RETENTION_ACTIONS.get(feature)

                    if direction == "Risk increasing"

                    else None
                )
            })

        return records

    return {

        "risk_increasing_factors": build_records(
            positive,
            "Risk increasing"
        ),

        "risk_decreasing_factors": build_records(
            negative,
            "Risk decreasing"
        ),

        "contribution_unit": "calibrated_log_odds"
    }


