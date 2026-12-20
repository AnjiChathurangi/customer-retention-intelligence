"""Reusable synthetic datasets for data quality testing."""

import pandas as pd
import pytest

from src.data_validation import EXPECTED_COLUMNS


@pytest.fixture
def valid_customer_row():

    return {
        "customerID": "0001-ABCDE",
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 12,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 85.50,
        "TotalCharges": 1026.00,
        "Churn": "Yes",
    }


@pytest.fixture
def valid_dataset(valid_customer_row):

    records = []

    for index in range(40):

        record = {
            **valid_customer_row,
            "customerID": f"{index:04d}-ABCDE",
            "Churn": "Yes" if index < 10 else "No",
        }

        records.append(record)

    return pd.DataFrame(
        records,
        columns=EXPECTED_COLUMNS,
    )


@pytest.fixture
def ingestion_row(valid_customer_row):

    return {
        **{
            key: str(value)
            for key, value in valid_customer_row.items()
        },
        "dataset_partition": "train",
    }