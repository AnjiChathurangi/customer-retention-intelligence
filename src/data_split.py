
"""Reproducible dataset splitting utilities."""

import pandas as pd

from sklearn.model_selection import train_test_split

from src.data_validation import (
    validate_dataset,
    IDENTIFIER_COLUMN,
    TARGET_COLUMN
)


RANDOM_STATE = 42

TEST_SIZE = 0.20


def split_dataset(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create stratified training and testing datasets."""

    validation_report = validate_dataset(df)

    if not validation_report["is_valid"]:
        raise ValueError(
            f"Dataset validation failed: "
            f"{validation_report['errors']}"
        )

    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df[TARGET_COLUMN]
    )

    return (
        train_df.copy(),
        test_df.copy()
    )


def validate_split(
    original_df: pd.DataFrame,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame
) -> dict:
    """Verify dataset partition integrity."""

    original_ids = set(
        original_df[IDENTIFIER_COLUMN]
    )

    train_ids = set(
        train_df[IDENTIFIER_COLUMN]
    )

    test_ids = set(
        test_df[IDENTIFIER_COLUMN]
    )

    overlapping_ids = train_ids.intersection(
        test_ids
    )

    return {
        "original_rows": len(original_df),
        "training_rows": len(train_df),
        "testing_rows": len(test_df),
        "all_rows_preserved": (
            len(train_df) + len(test_df)
            == len(original_df)
        ),
        "overlapping_customers": len(
            overlapping_ids
        ),
        "all_customers_preserved": (
            train_ids.union(test_ids)
            == original_ids
        ),
        "training_ids_unique": (
            train_df[IDENTIFIER_COLUMN].is_unique
        ),
        "testing_ids_unique": (
            test_df[IDENTIFIER_COLUMN].is_unique
        )
    }


def summarize_split(
    original_df: pd.DataFrame,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame
) -> pd.DataFrame:
    """Summarize target distribution across partitions."""

    summary = []

    datasets = {
        "Original": original_df,
        "Training": train_df,
        "Testing": test_df
    }

    for name, dataset in datasets.items():

        counts = dataset[TARGET_COLUMN].value_counts()

        summary.append({
            "Dataset": name,
            "Total Customers": len(dataset),
            "Not Churned": int(counts.get("No", 0)),
            "Churned": int(counts.get("Yes", 0)),
            "Churn Rate (%)": (
                (dataset[TARGET_COLUMN] == "Yes").mean()
                * 100
            )
        })

    return pd.DataFrame(summary)
