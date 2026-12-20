"""Validation tests for API request schemas."""

import pytest

from pydantic import ValidationError

from src.preprocessing import RAW_FEATURES

from src.api.schemas.customer import (
    CustomerFeatures,
)

from src.api.schemas.prediction import (
    BatchPredictionRequest,
    StoredPredictionRequest,
)


@pytest.fixture
def valid_customer():

    return {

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

        "MonthlyCharges": 85.5,

        "TotalCharges": 1026.0,
    }


def test_valid_customer(valid_customer):

    customer = CustomerFeatures.model_validate(
        valid_customer
    )

    assert customer.tenure == 12

    assert customer.MonthlyCharges == 85.5


def test_model_feature_schema(valid_customer):

    customer = CustomerFeatures.model_validate(
        valid_customer
    )

    assert set(customer.model_dump()) == set(
        RAW_FEATURES
    )


@pytest.mark.parametrize(
    "field, value",
    [

        ("tenure", -1),

        ("tenure", 1.5),

        ("SeniorCitizen", 2),

        ("MonthlyCharges", -10),

        ("TotalCharges", -100),

        ("MonthlyCharges", float("inf")),

        ("MonthlyCharges", float("nan")),

        ("Contract", ""),

        ("InternetService", "   "),

        ("TotalCharges", None),
    ],
)
def test_invalid_customer(
    valid_customer,
    field,
    value,
):

    valid_customer[field] = value

    with pytest.raises(ValidationError):

        CustomerFeatures.model_validate(
            valid_customer
        )


def test_zero_tenure_missing_charges(
    valid_customer,
):

    valid_customer["tenure"] = 0

    valid_customer["TotalCharges"] = None

    customer = CustomerFeatures.model_validate(
        valid_customer
    )

    assert customer.TotalCharges is None


def test_missing_feature(valid_customer):

    del valid_customer["Contract"]

    with pytest.raises(ValidationError):

        CustomerFeatures.model_validate(
            valid_customer
        )


def test_unexpected_target(valid_customer):

    valid_customer["Churn"] = "Yes"

    with pytest.raises(ValidationError):

        CustomerFeatures.model_validate(
            valid_customer
        )


def test_unknown_category(valid_customer):

    valid_customer["Contract"] = "New contract type"

    customer = CustomerFeatures.model_validate(
        valid_customer
    )

    assert customer.Contract == "New contract type"


def test_valid_batch(valid_customer):

    request = BatchPredictionRequest(

        customers=[

            valid_customer,

            valid_customer,
        ]
    )

    assert len(request.customers) == 2


def test_empty_batch():

    with pytest.raises(ValidationError):

        BatchPredictionRequest(customers=[])


def test_oversized_batch(valid_customer):

    with pytest.raises(ValidationError):

        BatchPredictionRequest(

            customers=[valid_customer] * 1001
        )


def test_valid_snapshot_request():

    request = StoredPredictionRequest(

        snapshot_id=1
    )

    assert request.include_explanations is True


def test_invalid_snapshot_id():

    with pytest.raises(ValidationError):

        StoredPredictionRequest(

            snapshot_id=0
        )