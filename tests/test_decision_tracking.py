import numpy as np
import pandas as pd
import pytest

from src.decision_tracking import (

    load_decision_reports,

    validate_threshold_missing_values,

    extract_prefixed_metrics,

    build_decision_records,
)

from src.model_config import REPORTS_DIR


def test_prefixed_metric_extraction():

    result = extract_prefixed_metrics(

        {"recall": 0.75},

        ("recall",),

        "oof",
    )

    assert result == {
        "oof_recall": 0.75
    }


def test_missing_metric_rejected():

    with pytest.raises(ValueError):

        extract_prefixed_metrics(
            {},
            ("recall",),
            "oof",
        )


@pytest.mark.parametrize(
    "value",
    [np.nan, np.inf, -np.inf],
)
def test_nonfinite_metric_rejected(value):

    with pytest.raises(ValueError):

        extract_prefixed_metrics(

            {"recall": value},

            ("recall",),

            "oof",
        )


def test_undefined_roi_allowed():

    report = pd.DataFrame({

        "roi": [np.nan],

        "campaign_cost": [0.0],
    })

    validate_threshold_missing_values(
        report
    )


def test_invalid_missing_roi_rejected():

    report = pd.DataFrame({

        "roi": [np.nan],

        "campaign_cost": [100.0],
    })

    with pytest.raises(ValueError):

        validate_threshold_missing_values(
            report
        )


def test_other_missing_metric_rejected():

    report = pd.DataFrame({

        "roi": [1.0],

        "campaign_cost": [100.0],

        "recall": [np.nan],
    })

    with pytest.raises(ValueError):

        validate_threshold_missing_values(
            report
        )


@pytest.fixture(scope="module")
def decision_records():

    reports = load_decision_reports(
        REPORTS_DIR
    )

    return build_decision_records(
        reports,
        REPORTS_DIR,
    )


def test_decision_record_count(
    decision_records,
):

    assert len(decision_records) == 52


def test_unique_decision_identities(
    decision_records,
):

    identities = [

        (
            record["experiment_key"],
            record["run_name"],
        )

        for record in decision_records
    ]

    assert len(identities) == len(
        set(identities)
    )


def test_selected_calibration_count(
    decision_records,
):

    selected = [

        record

        for record in decision_records

        if record["tags"].get(
            "selected_calibration"
        ) == "true"
    ]

    assert len(selected) == 5


def test_production_evaluation_is_held_out(
    decision_records,
):

    production = [

        record

        for record in decision_records

        if record["experiment_key"]
        == "production"
    ]

    assert len(production) == 1

    assert production[0]["tags"][
        "evaluation_dataset"
    ] == "held_out_test"


def test_production_threshold_preserved(
    decision_records,
):

    production = next(

        record

        for record in decision_records

        if record["experiment_key"]
        == "production"
    )

    assert production["parameters"][
        "classification_threshold"
    ] == 0.35


def test_archive_preserves_trial_count(
    decision_records,
):

    archive = next(

        record

        for record in decision_records

        if record["tags"]["run_type"]
        == "decision_archive"
    )

    assert archive["metrics"][
        "threshold_evaluations"
    ] == 495

    assert archive["metrics"][
        "undefined_roi_count"
    ] == 40