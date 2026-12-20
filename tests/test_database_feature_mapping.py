"""Tests for database-to-model feature mapping."""

import math

from decimal import Decimal

import pytest

from src.preprocessing import RAW_FEATURES

from src.database.models import CustomerSnapshot

from src.database.feature_mapping import (

    FEATURE_COLUMN_MAPPING,

    validate_feature_mapping,

    snapshot_to_model_input,

    snapshots_to_dataframe,
)


@pytest.fixture
def customer_snapshot():

    return CustomerSnapshot(

        customer_id=1,

        gender="Female",

        senior_citizen=0,

        partner="No",

        dependents="No",

        tenure=12,

        phone_service="Yes",

        multiple_lines="No",

        internet_service="Fiber optic",

        online_security="No",

        online_backup="Yes",

        device_protection="No",

        tech_support="No",

        streaming_tv="Yes",

        streaming_movies="No",

        contract="Month-to-month",

        paperless_billing="Yes",

        payment_method="Electronic check",

        monthly_charges=Decimal("85.50"),

        total_charges=Decimal("1026.00"),

        observed_churn=True,

        dataset_partition="test",

        data_source="synthetic_test",
    )


def test_feature_mapping_valid():

    validate_feature_mapping()


def test_feature_mapping_count():

    assert len(FEATURE_COLUMN_MAPPING) == 19


def test_feature_mapping_schema():

    assert set(FEATURE_COLUMN_MAPPING) == set(RAW_FEATURES)


def test_snapshot_feature_order(customer_snapshot):

    result = snapshot_to_model_input(
        customer_snapshot
    )

    assert list(result) == list(RAW_FEATURES)


def test_snapshot_feature_values(customer_snapshot):

    result = snapshot_to_model_input(
        customer_snapshot
    )

    assert result["SeniorCitizen"] == 0

    assert result["Contract"] == "Month-to-month"

    assert result["MonthlyCharges"] == 85.50


def test_decimal_conversion(customer_snapshot):

    result = snapshot_to_model_input(
        customer_snapshot
    )

    assert isinstance(
        result["MonthlyCharges"],
        float,
    )

    assert isinstance(
        result["TotalCharges"],
        float,
    )


def test_missing_total_charges(customer_snapshot):

    customer_snapshot.tenure = 0

    customer_snapshot.total_charges = None

    result = snapshot_to_model_input(
        customer_snapshot
    )

    assert math.isnan(result["TotalCharges"])


def test_metadata_excluded(customer_snapshot):

    result = snapshot_to_model_input(
        customer_snapshot
    )

    excluded = {

        "customer_id",

        "observed_churn",

        "dataset_partition",

        "Churn",

        "data_source",
    }

    assert not excluded.intersection(result)


def test_single_snapshot_dataframe(customer_snapshot):

    result = snapshots_to_dataframe(
        [customer_snapshot]
    )

    assert result.shape == (1, 19)

    assert list(result.columns) == list(RAW_FEATURES)


def test_multiple_snapshot_dataframe(customer_snapshot):

    result = snapshots_to_dataframe(

        [
            customer_snapshot,
            customer_snapshot,
        ]
    )

    assert result.shape == (2, 19)


def test_empty_snapshot_batch():

    with pytest.raises(
        ValueError,
        match="At least one",
    ):

        snapshots_to_dataframe([])


def test_invalid_snapshot_type():

    with pytest.raises(
        TypeError,
        match="CustomerSnapshot",
    ):

        snapshot_to_model_input({})


def test_unknown_category_preserved(customer_snapshot):

    customer_snapshot.internet_service = "New service"

    result = snapshot_to_model_input(
        customer_snapshot
    )

    assert result["InternetService"] == "New service"


def test_snapshot_not_modified(customer_snapshot):

    original_value = customer_snapshot.monthly_charges

    snapshot_to_model_input(customer_snapshot)

    assert (
        customer_snapshot.monthly_charges
        == original_value
    )

    assert isinstance(
        customer_snapshot.monthly_charges,
        Decimal,
    )


def test_missing_feature_mapping_rejected(monkeypatch):

    monkeypatch.delitem(
        FEATURE_COLUMN_MAPPING,
        "gender",
    )

    with pytest.raises(
        ValueError,
        match="does not match",
    ):

        validate_feature_mapping()


def test_duplicate_feature_mapping_rejected(monkeypatch):

    monkeypatch.setitem(

        FEATURE_COLUMN_MAPPING,

        "gender",

        "partner",
    )

    with pytest.raises(
        ValueError,
        match="Duplicate",
    ):

        validate_feature_mapping()


def test_unknown_database_column_rejected(monkeypatch):

    monkeypatch.setitem(

        FEATURE_COLUMN_MAPPING,

        "gender",

        "nonexistent_column",
    )

    with pytest.raises(
        ValueError,
        match="do not exist",
    ):

        validate_feature_mapping()