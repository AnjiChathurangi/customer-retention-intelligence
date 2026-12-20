"""Tests for reproducible stratified data splitting."""

import pandas as pd
import pytest

from src.data_split import (
    RANDOM_STATE,
    TEST_SIZE,
    split_dataset,
    validate_split,
    summarize_split,
)


def test_default_configuration():

    assert RANDOM_STATE == 42

    assert TEST_SIZE == 0.20


def test_default_split_sizes(valid_dataset):

    train, test = split_dataset(valid_dataset)

    assert len(train) == 32

    assert len(test) == 8


def test_stratified_target_distribution(
    valid_dataset,
):

    train, test = split_dataset(valid_dataset)

    original_rate = (
        valid_dataset["Churn"] == "Yes"
    ).mean()

    train_rate = (
        train["Churn"] == "Yes"
    ).mean()

    test_rate = (
        test["Churn"] == "Yes"
    ).mean()

    assert train_rate == pytest.approx(
        original_rate
    )

    assert test_rate == pytest.approx(
        original_rate
    )


def test_split_reproducibility(valid_dataset):

    train_a, test_a = split_dataset(
        valid_dataset,
        random_state=42,
    )

    train_b, test_b = split_dataset(
        valid_dataset,
        random_state=42,
    )

    pd.testing.assert_frame_equal(
        train_a,
        train_b,
    )

    pd.testing.assert_frame_equal(
        test_a,
        test_b,
    )


def test_different_random_state(valid_dataset):

    train_a, _ = split_dataset(
        valid_dataset,
        random_state=42,
    )

    train_b, _ = split_dataset(
        valid_dataset,
        random_state=100,
    )

    assert set(train_a["customerID"]) != (
        set(train_b["customerID"])
    )


@pytest.mark.parametrize(
    "test_size,expected_train,expected_test",
    [
        (0.25, 30, 10),
        (0.30, 28, 12),
        (0.50, 20, 20),
    ],
)
def test_custom_split_sizes(
    valid_dataset,
    test_size,
    expected_train,
    expected_test,
):

    train, test = split_dataset(
        valid_dataset,
        test_size=test_size,
    )

    assert len(train) == expected_train

    assert len(test) == expected_test


@pytest.mark.parametrize(
    "test_size",
    [0.0, -0.1, 1.0, 1.5],
)
def test_invalid_test_size(
    valid_dataset,
    test_size,
):

    with pytest.raises(ValueError):

        split_dataset(
            valid_dataset,
            test_size=test_size,
        )


def test_invalid_dataset_rejected(valid_dataset):

    dataset = valid_dataset.drop(
        columns=["Churn"]
    )

    with pytest.raises(
        ValueError,
        match="Dataset validation failed",
    ):

        split_dataset(dataset)


def test_no_customer_overlap(valid_dataset):

    train, test = split_dataset(valid_dataset)

    assert set(train["customerID"]).isdisjoint(
        test["customerID"]
    )


def test_all_customers_preserved(valid_dataset):

    train, test = split_dataset(valid_dataset)

    combined = pd.concat([train, test])

    pd.testing.assert_frame_equal(
        combined.sort_index(),
        valid_dataset.sort_index(),
    )


def test_valid_split_report(valid_dataset):

    train, test = split_dataset(valid_dataset)

    result = validate_split(
        valid_dataset,
        train,
        test,
    )

    assert result == {
        "original_rows": 40,
        "training_rows": 32,
        "testing_rows": 8,
        "all_rows_preserved": True,
        "overlapping_customers": 0,
        "all_customers_preserved": True,
        "training_ids_unique": True,
        "testing_ids_unique": True,
    }


def test_split_detects_overlapping_customers(
    valid_dataset,
):

    train, test = split_dataset(valid_dataset)

    test = pd.concat(
        [test, train.iloc[[0]]],
        ignore_index=True,
    )

    result = validate_split(
        valid_dataset,
        train,
        test,
    )

    assert result["overlapping_customers"] == 1

    assert result["all_rows_preserved"] is False


def test_split_detects_missing_customers(
    valid_dataset,
):

    train, test = split_dataset(valid_dataset)

    test = test.iloc[1:]

    result = validate_split(
        valid_dataset,
        train,
        test,
    )

    assert result["all_customers_preserved"] is False

    assert result["all_rows_preserved"] is False


@pytest.mark.parametrize(
    "partition",
    ["train", "test"],
)
def test_split_detects_duplicate_ids(
    valid_dataset,
    partition,
):

    train, test = split_dataset(valid_dataset)

    if partition == "train":

        train = pd.concat(
            [train, train.iloc[[0]]],
            ignore_index=True,
        )

    else:

        test = pd.concat(
            [test, test.iloc[[0]]],
            ignore_index=True,
        )

    result = validate_split(
        valid_dataset,
        train,
        test,
    )

    key = (
        "training_ids_unique"
        if partition == "train"
        else "testing_ids_unique"
    )

    assert not result[key]


def test_split_summary(valid_dataset):

    train, test = split_dataset(valid_dataset)

    summary = summarize_split(
        valid_dataset,
        train,
        test,
    )

    assert summary["Dataset"].tolist() == [
        "Original",
        "Training",
        "Testing",
    ]

    assert summary["Total Customers"].tolist() == [
        40, 32, 8
    ]

    assert summary["Not Churned"].tolist() == [
        30, 24, 6
    ]

    assert summary["Churned"].tolist() == [
        10, 8, 2
    ]

    assert summary["Churn Rate (%)"].tolist() == (
        pytest.approx([25, 25, 25])
    )


def test_summary_missing_target_class(valid_dataset):

    no_churn = valid_dataset[
        valid_dataset["Churn"] == "No"
    ]

    churn = valid_dataset[
        valid_dataset["Churn"] == "Yes"
    ]

    summary = summarize_split(
        valid_dataset,
        no_churn,
        churn,
    )

    assert summary.loc[1, "Churned"] == 0

    assert summary.loc[2, "Not Churned"] == 0


def test_split_does_not_modify_input(valid_dataset):

    original = valid_dataset.copy(deep=True)

    train, test = split_dataset(valid_dataset)

    train.loc[:, "tenure"] = 99

    test.loc[:, "tenure"] = 99

    pd.testing.assert_frame_equal(
        valid_dataset,
        original,
    )