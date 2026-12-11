"""
Reusable classification evaluation utilities for
the Customer Retention Intelligence Platform.
"""

import numpy as np
import pandas as pd

from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    cross_val_predict
)

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    make_scorer
)

from src.model_config import (
    RANDOM_STATE,
    N_SPLITS,
    CLASSIFICATION_THRESHOLD
)

def build_cv_splitter():
    """
    Create a reproducible stratified
    cross-validation splitter.
    """

    return StratifiedKFold(

        n_splits=N_SPLITS,

        shuffle=True,

        random_state=RANDOM_STATE

    )

def build_scoring_metrics():
    """
    Define classification scoring metrics
    used during cross-validation.
    """

    scoring = {

        "accuracy": "accuracy",

        "balanced_accuracy":
            "balanced_accuracy",

        "precision": make_scorer(
            precision_score,
            zero_division=0
        ),

        "recall": make_scorer(
            recall_score,
            zero_division=0
        ),

        "f1": make_scorer(
            f1_score,
            zero_division=0
        ),

        "specificity": make_scorer(
            recall_score,
            pos_label=0,
            zero_division=0
        ),

        "roc_auc": "roc_auc",

        "average_precision":
            "average_precision"

    }

    return scoring

def evaluate_model_cv(
    model_pipeline,
    X,
    y,
    model_name,
    feature_set,
    imbalance_strategy="none",
    n_jobs=1
):
    """
    Evaluate a classification pipeline using
    stratified cross-validation.

    Returns
    -------
    pd.DataFrame
        Performance metrics for every fold.
    """

    cv = build_cv_splitter()

    scoring = build_scoring_metrics()

    cv_results = cross_validate(

        estimator=model_pipeline,

        X=X,

        y=y,

        cv=cv,

        scoring=scoring,

        return_train_score=True,

        n_jobs=n_jobs,

        error_score="raise"

    )

    fold_results = pd.DataFrame(
        cv_results
    )

    fold_results.insert(

        0,

        "fold",

        np.arange(
            1,
            len(fold_results) + 1
        )

    )

    fold_results.insert(
        0,
        "imbalance_strategy",
        imbalance_strategy
    )

    fold_results.insert(
        0,
        "feature_set",
        feature_set
    )

    fold_results.insert(
        0,
        "model",
        model_name
    )

    return fold_results

def summarize_cv_results(
    fold_results
):
    """
    Summarize fold-level model performance
    using means and standard deviations.

    Returns
    -------
    pd.DataFrame
        One summary row per experiment.
    """

    group_columns = [

        "model",

        "feature_set",

        "imbalance_strategy"

    ]

    metric_columns = [

        column

        for column in fold_results.columns

        if column.startswith(
            ("train_", "test_")
        )

        or column in [
            "fit_time",
            "score_time"
        ]

    ]

    summary = (

        fold_results

        .groupby(
            group_columns,
            sort=False
        )[metric_columns]

        .agg(["mean", "std"])

    )

    summary.columns = [

        f"{metric}_{statistic}"

        for metric, statistic
        in summary.columns

    ]

    summary = summary.reset_index()

    return summary

def generate_oof_predictions(
    model_pipeline,
    X,
    y,
    threshold=CLASSIFICATION_THRESHOLD,
    n_jobs=1
):
    """
    Generate out-of-fold churn probabilities
    and predicted classes.

    Returns
    -------
    pd.DataFrame
        Actual targets, predicted probabilities
        and predicted classes.
    """

    if not 0 <= threshold <= 1:

        raise ValueError(
            "Threshold must be between 0 and 1."
        )

    cv = build_cv_splitter()

    probabilities = cross_val_predict(

        estimator=model_pipeline,

        X=X,

        y=y,

        cv=cv,

        method="predict_proba",

        n_jobs=n_jobs

    )

    churn_probabilities = probabilities[:, 1]

    predicted_classes = (

        churn_probabilities >= threshold

    ).astype(int)

    predictions = pd.DataFrame({

        "actual": np.asarray(y),

        "churn_probability":
            churn_probabilities,

        "predicted":
            predicted_classes

    }, index=X.index)

    return predictions

def evaluate_predictions(
    y_true,
    y_pred,
    y_probability
):
    """
    Calculate classification metrics from
    predictions and positive-class probabilities.

    Returns
    -------
    dict
        Classification metrics and confusion
        matrix counts.
    """

    tn, fp, fn, tp = confusion_matrix(

        y_true,

        y_pred,

        labels=[0, 1]

    ).ravel()

    metrics = {

        "accuracy": accuracy_score(
            y_true,
            y_pred
        ),

        "balanced_accuracy":
            balanced_accuracy_score(
                y_true,
                y_pred
            ),

        "precision": precision_score(
            y_true,
            y_pred,
            zero_division=0
        ),

        "recall": recall_score(
            y_true,
            y_pred,
            zero_division=0
        ),

        "specificity": recall_score(
            y_true,
            y_pred,
            pos_label=0,
            zero_division=0
        ),

        "f1": f1_score(
            y_true,
            y_pred,
            zero_division=0
        ),

        "roc_auc": roc_auc_score(
            y_true,
            y_probability
        ),

        "average_precision":
            average_precision_score(
                y_true,
                y_probability
            ),

        "true_negatives": int(tn),

        "false_positives": int(fp),

        "false_negatives": int(fn),

        "true_positives": int(tp)

    }

    return metrics