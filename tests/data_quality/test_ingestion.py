"""Unit tests for historical dataset ingestion."""

from decimal import Decimal, InvalidOperation

import pandas as pd
import pytest

from src.database.ingestion import (
    DATA_SOURCE,
    EXPECTED_PARTITION_COUNTS,
    load_customer_dataset,
    build_snapshot_record,
    iter_batches,
)

from src.database.feature_mapping import (
    FEATURE_COLUMN_MAPPING,
)


@pytest.fixture
def partition_files(
    tmp_path,
    valid_customer_row,
):

    records = []

    for index in range(7043):

        records.append({
            **valid_customer_row,
            "customerID": f"{index:04d}-ABCDE",
            "Churn": (
                "Yes" if index < 1869 else "No"
            ),
        })

    dataset = pd.DataFrame(records)

    train_path = tmp_path / "train.csv"

    test_path = tmp_path / "test.csv"

    dataset.iloc[:5634].to_csv(
        train_path,
        index=False,
    )

    dataset.iloc[5634:].to_csv(
        test_path,
        index=False,
    )

    return train_path, test_path


# Dataset loading


def test_load_valid_partitions(partition_files):

    train_path, test_path = partition_files

    result = load_customer_dataset(
        train_path,
        test_path,
    )

    assert len(result) == 7043

    assert result["customerID"].is_unique

    assert result[
        "dataset_partition"
    ].value_counts().to_dict() == (
        EXPECTED_PARTITION_COUNTS
    )

    assert result["Churn"].value_counts().to_dict() == {
        "No": 5174,
        "Yes": 1869,
    }


@pytest.mark.parametrize(
    "partition_index",
    [0, 1],
)
def test_unexpected_partition_columns(
    partition_files,
    partition_index,
):

    path = partition_files[partition_index]

    dataset = pd.read_csv(path)

    dataset.drop(
        columns=["Contract"]
    ).to_csv(
        path,
        index=False,
    )

    with pytest.raises(
        ValueError,
        match="Unexpected columns",
    ):

        load_customer_dataset(*partition_files)


@pytest.mark.parametrize(
    "partition_index",
    [0, 1],
)
def test_unexpected_partition_record_count(
    partition_files,
    partition_index,
):

    path = partition_files[partition_index]

    dataset = pd.read_csv(path)

    dataset.iloc[1:].to_csv(
        path,
        index=False,
    )

    with pytest.raises(
        ValueError,
        match="Unexpected record count",
    ):

        load_customer_dataset(*partition_files)


@pytest.mark.parametrize(
    "identifier",
    ["", "   "],
)
def test_empty_customer_identifiers(
    partition_files,
    identifier,
):

    train_path, _ = partition_files

    dataset = pd.read_csv(
        train_path,
        dtype=str,
    )

    dataset.loc[0, "customerID"] = identifier

    dataset.to_csv(train_path, index=False)

    with pytest.raises(
        ValueError,
        match="Empty customer identifiers",
    ):

        load_customer_dataset(*partition_files)


def test_duplicate_identifiers_across_partitions(
    partition_files,
):

    train_path, test_path = partition_files

    train = pd.read_csv(train_path)

    test = pd.read_csv(test_path)

    test.loc[0, "customerID"] = (
        train.loc[0, "customerID"]
    )

    test.to_csv(test_path, index=False)

    with pytest.raises(
        ValueError,
        match="Duplicate customer identifiers",
    ):

        load_customer_dataset(*partition_files)


def test_invalid_churn_labels(partition_files):

    train_path, _ = partition_files

    dataset = pd.read_csv(train_path)

    dataset.loc[0, "Churn"] = "Unknown"

    dataset.to_csv(train_path, index=False)

    with pytest.raises(
        ValueError,
        match="Invalid churn labels",
    ):

        load_customer_dataset(*partition_files)


def test_unexpected_churn_distribution(
    partition_files,
):

    train_path, _ = partition_files

    dataset = pd.read_csv(train_path)

    dataset.loc[0, "Churn"] = "No"

    dataset.to_csv(train_path, index=False)

    with pytest.raises(
        ValueError,
        match="Unexpected churn distribution",
    ):

        load_customer_dataset(*partition_files)


# Snapshot conversion


def test_valid_snapshot_record(ingestion_row):

    result = build_snapshot_record(
        ingestion_row,
        internal_customer_id=100,
    )

    assert result["customer_id"] == 100

    assert result["data_source"] == DATA_SOURCE

    assert result["dataset_partition"] == "train"

    assert result["observed_churn"] is True

    assert result["snapshot_at"] is None

    assert result["tenure"] == 12

    assert result["senior_citizen"] == 0

    assert result["monthly_charges"] == (
        Decimal("85.50")
    )

    assert result["total_charges"] == (
        Decimal("1026.00")
    )

    assert isinstance(
        result["monthly_charges"],
        Decimal,
    )

    assert isinstance(
        result["tenure"],
        int,
    )

    assert set(
        FEATURE_COLUMN_MAPPING.values()
    ).issubset(result)


@pytest.mark.parametrize(
    "label,expected",
    [
        ("Yes", True),
        ("No", False),
    ],
)
def test_churn_label_mapping(
    ingestion_row,
    label,
    expected,
):

    ingestion_row["Churn"] = label

    result = build_snapshot_record(
        ingestion_row,
        internal_customer_id=1,
    )

    assert result["observed_churn"] is expected


@pytest.mark.parametrize(
    "feature,value,message",
    [
        (
            "SeniorCitizen",
            "2",
            "Invalid SeniorCitizen value",
        ),
        (
            "SeniorCitizen",
            "-1",
            "Invalid SeniorCitizen value",
        ),
        (
            "SeniorCitizen",
            "0.5",
            "Invalid integer",
        ),
        (
            "SeniorCitizen",
            "NaN",
            "Invalid SeniorCitizen",
        ),
        (
            "tenure",
            "-1",
            "Negative tenure",
        ),
        (
            "tenure",
            "1.5",
            "Invalid integer",
        ),
        (
            "tenure",
            "Infinity",
            "Invalid tenure",
        ),
        (
            "tenure",
            "NaN",
            "Invalid tenure",
        ),
        (
            "MonthlyCharges",
            "-1",
            "Invalid MonthlyCharges",
        ),
        (
            "MonthlyCharges",
            "Infinity",
            "Invalid MonthlyCharges",
        ),
        (
            "MonthlyCharges",
            "NaN",
            "Invalid MonthlyCharges",
        ),
        (
            "TotalCharges",
            "-1",
            "Invalid TotalCharges",
        ),
        (
            "TotalCharges",
            "Infinity",
            "Invalid TotalCharges",
        ),
        (
            "TotalCharges",
            "NaN",
            "Invalid TotalCharges",
        ),
        (
            "Contract",
            "",
            "Empty category",
        ),
        (
            "gender",
            "   ",
            "Empty category",
        ),
    ],
)
def test_invalid_snapshot_values(
    ingestion_row,
    feature,
    value,
    message,
):

    ingestion_row[feature] = value

    with pytest.raises(
        ValueError,
        match=message,
    ):

        build_snapshot_record(
            ingestion_row,
            internal_customer_id=1,
        )


@pytest.mark.parametrize(
    "feature",
    [
        "tenure",
        "SeniorCitizen",
        "MonthlyCharges",
        "TotalCharges",
    ],
)
def test_non_numeric_snapshot_values(
    ingestion_row,
    feature,
):

    ingestion_row[feature] = "invalid"

    with pytest.raises(InvalidOperation):

        build_snapshot_record(
            ingestion_row,
            internal_customer_id=1,
        )


@pytest.mark.parametrize(
    "value",
    ["", "   "],
)
def test_zero_tenure_missing_total_charges(
    ingestion_row,
    value,
):

    ingestion_row["tenure"] = "0"

    ingestion_row["TotalCharges"] = value

    result = build_snapshot_record(
        ingestion_row,
        internal_customer_id=1,
    )

    assert result["tenure"] == 0

    assert result["total_charges"] is None


def test_positive_tenure_missing_total_charges(
    ingestion_row,
):

    ingestion_row["TotalCharges"] = ""

    with pytest.raises(
        ValueError,
        match="Unexpected missing TotalCharges",
    ):

        build_snapshot_record(
            ingestion_row,
            internal_customer_id=1,
        )


def test_snapshot_conversion_preserves_input(
    ingestion_row,
):

    original = ingestion_row.copy()

    build_snapshot_record(
        ingestion_row,
        internal_customer_id=1,
    )

    assert ingestion_row == original


# Batch processing


@pytest.mark.parametrize(
    "records,batch_size,expected",
    [
        ([], 2, []),
        ([1], 2, [[1]]),
        ([1, 2], 2, [[1, 2]]),
        (
            [1, 2, 3, 4],
            2,
            [[1, 2], [3, 4]],
        ),
        (
            [1, 2, 3, 4, 5],
            2,
            [[1, 2], [3, 4], [5]],
        ),
    ],
)
def test_iter_batches(
    records,
    batch_size,
    expected,
):

    assert list(
        iter_batches(records, batch_size)
    ) == expected


def test_default_batch_size():

    records = list(range(2500))

    batches = list(iter_batches(records))

    assert [len(batch) for batch in batches] == [
        1000,
        1000,
        500,
    ]


def test_invalid_zero_batch_size():

    with pytest.raises(ValueError):

        list(iter_batches([1, 2], 0))