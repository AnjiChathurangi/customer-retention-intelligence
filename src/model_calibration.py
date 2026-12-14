import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold

from sklearn.metrics import (
    brier_score_loss,
    log_loss,
    roc_auc_score,
    average_precision_score
)

from src.model_config import (
    RANDOM_STATE,
    CALIBRATION_METHODS,
    CALIBRATION_N_SPLITS
)

from src.model_evaluation import (
    generate_oof_predictions
)

def build_calibration_splitter():
    """
    Create the inner cross-validation splitter
    used for probability calibration.
    """

    return StratifiedKFold(
        n_splits=CALIBRATION_N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

def build_calibrated_model(
    model_pipeline,
    method="uncalibrated"
):
    """
    Return an unfitted model with the requested
    probability calibration strategy.
    """

    if method not in CALIBRATION_METHODS:

        raise ValueError(
            f"Unsupported calibration method: {method}"
        )

    if method == "uncalibrated":

        return clone(model_pipeline)

    return CalibratedClassifierCV(
        estimator=clone(model_pipeline),
        method=method,
        cv=build_calibration_splitter(),
        ensemble=False,
        n_jobs=1
    )

def evaluate_probability_quality(
    y_true,
    y_probability
):
    """
    Evaluate probability accuracy and
    classification ranking performance.
    """

    y_true = np.asarray(y_true)

    probabilities = np.asarray(
        y_probability,
        dtype=float
    )

    if (
        y_true.ndim != 1
        or probabilities.ndim != 1
    ):

        raise ValueError(
            "Inputs must be one-dimensional."
        )

    if (
        len(y_true) != len(probabilities)
        or len(y_true) == 0
    ):

        raise ValueError(
            "Inputs must have equal non-zero lengths."
        )

    if not np.isin(y_true, [0, 1]).all():

        raise ValueError(
            "Target values must be binary."
        )

    if len(np.unique(y_true)) != 2:

        raise ValueError(
            "Both target classes are required."
        )

    if not np.isfinite(probabilities).all():

        raise ValueError(
            "Probabilities must be finite."
        )

    if (
        (probabilities < 0).any()
        or (probabilities > 1).any()
    ):

        raise ValueError(
            "Probabilities must be between 0 and 1."
        )

    return {
        "brier_score": brier_score_loss(
            y_true,
            probabilities
        ),

        "log_loss": log_loss(
            y_true,
            probabilities,
            labels=[0, 1]
        ),

        "roc_auc": roc_auc_score(
            y_true,
            probabilities
        ),

        "average_precision":
            average_precision_score(
                y_true,
                probabilities
            )
    }

def generate_calibrated_oof_predictions(
    model_pipeline,
    X,
    y,
    method
):
    """
    Generate out-of-fold probabilities using
    calibration fitted inside each outer fold.
    """

    calibrated_model = build_calibrated_model(
        model_pipeline=model_pipeline,
        method=method
    )

    return generate_oof_predictions(
        model_pipeline=calibrated_model,
        X=X,
        y=y,
        n_jobs=1
    )

