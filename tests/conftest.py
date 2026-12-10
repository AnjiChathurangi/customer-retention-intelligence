"""Shared fixtures for customer preprocessing tests."""

import pandas as pd
import pytest

from src.preprocessing import RAW_FEATURES


@pytest.fixture
def sample_customers():
    """Return synthetic raw customer records."""

    customer = {

        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",

        "tenure": 12,

        "PhoneService": "Yes",
        "MultipleLines": "No",

        "InternetService": "DSL",

        "OnlineSecurity": "Yes",
        "OnlineBackup": "No",
        "DeviceProtection": "Yes",
        "TechSupport": "Yes",
        "StreamingTV": "No",
        "StreamingMovies": "No",

        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",

        "MonthlyCharges": 70.0,
        "TotalCharges": "840.0"
    }

    second_customer = customer.copy()

    second_customer.update({

        "gender": "Male",
        "SeniorCitizen": 1,
        "tenure": 0,
        "MonthlyCharges": 50.0,
        "TotalCharges": " ",

        "PaymentMethod":
            "Bank transfer (automatic)"
    })

    third_customer = customer.copy()

    third_customer.update({

        "tenure": 48,
        "MonthlyCharges": 90.0,
        "TotalCharges": "4200.0",
        "InternetService": "Fiber optic",
        "Contract": "Two year"
    })

    return pd.DataFrame(
        [
            customer,
            second_customer,
            third_customer
        ],
        columns=RAW_FEATURES
    )