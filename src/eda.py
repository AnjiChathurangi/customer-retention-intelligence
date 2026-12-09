"""Reusable exploratory data analysis utilities."""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from scipy.stats import chi2_contingency

def summarize_churn(
        df: pd.DataFrame,
        group_column: str
) -> pd.DataFrame:
    """Calculate churn statistics for customer groups."""

    summary = (
        df.groupby(
            group_column,
            observed=True,
            dropna=False
        )
        .agg(
            total_customers=("ChurnFlag", "size"),
            churned_customers=("ChurnFlag", "sum"),
            churn_rate=("ChurnFlag", "mean")
        )
        .reset_index()
    )

    summary["retained_customers"] = (
        summary["total_customers"]
        - summary["churned_customers"]
    )

    summary["churn_rate"] = (
        summary["churn_rate"] * 100
    )

    return summary.sort_values(
        "churn_rate",
        ascending=False
    ).reset_index(drop=True)


def plot_churn_rate(
    df: pd.DataFrame,
    group_column: str,
    title: str | None = None
):
    """Visualize churn rates across customer groups."""

    summary = summarize_churn(
        df,
        group_column
    )

    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    sns.barplot(
        data=summary,
        x="churn_rate",
        y=group_column,
        color="steelblue",
        ax=ax
    )

    for container in ax.containers:

        ax.bar_label(
            container,
            fmt="%.1f%%",
            padding=4
        )

    ax.set_title(
        title or f"Churn Rate by {group_column}"
    )

    ax.set_xlabel("Churn Rate (%)")
    ax.set_ylabel(group_column)
    ax.set_xlim(0, 110)

    plt.tight_layout()

    return fig, ax


def plot_numerical_distribution(
    df: pd.DataFrame,
    column: str
):
    """Visualize a numerical feature distribution."""

    fig, axes = plt.subplots(
        1, 2,
        figsize=(12, 4)
    )

    sns.histplot(
        data=df,
        x=column,
        kde=True,
        color="steelblue",
        ax=axes[0]
    )

    sns.boxplot(
        data=df,
        x=column,
        color="steelblue",
        ax=axes[1]
    )

    axes[0].set_title(
        f"Distribution of {column}"
    )

    axes[1].set_title(
        f"Box Plot of {column}"
    )

    plt.tight_layout()

    return fig, axes


def calculate_cramers_v(
    df: pd.DataFrame,
    column_a: str,
    column_b: str
) -> float:
    """Calculate categorical association using Cramer's V."""

    contingency_table = pd.crosstab(
        df[column_a],
        df[column_b]
    )

    rows, columns = contingency_table.shape

    n = contingency_table.to_numpy().sum()

    denominator = n * min(
        rows - 1,
        columns - 1
    )

    if denominator == 0:
        return np.nan

    chi2, _, _, _ = chi2_contingency(
        contingency_table,
        correction=False
    )

    return float(
        np.sqrt(chi2 / denominator)
    )