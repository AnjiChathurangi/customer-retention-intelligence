"""
Feature group definitions for the Customer Retention
Intelligence Platform.

Defines baseline and enhanced feature groups used
during machine learning preprocessing.
"""

# Baseline categorical features

BASELINE_CATEGORICAL_FEATURES = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod"
]

# Baseline numerical features

BASELINE_NUMERICAL_FEATURES = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]

# Baseline binary features

BASELINE_BINARY_FEATURES = [
    "SeniorCitizen"
]

# Enhanced categorical features

ENHANCED_CATEGORICAL_FEATURES = (
    BASELINE_CATEGORICAL_FEATURES + ["TenureGroup"]
)

# Enhanced numerical features

ENHANCED_NUMERICAL_FEATURES = (
    BASELINE_NUMERICAL_FEATURES
    + [
        "TotalServices",
        "AverageMonthlySpend",
        "ChargeDifference"
    ]
)


# Enhanced binary features

ENHANCED_BINARY_FEATURES = (
    BASELINE_BINARY_FEATURES
    + [
        "IsAutomaticPayment",
        "HasInternetService",
        "HasTechSupport"
    ]
)