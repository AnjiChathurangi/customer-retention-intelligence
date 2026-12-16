"""Validate a packaged MLflow model independently."""

import argparse
import json
import sys

from pathlib import Path

import mlflow
import numpy as np
import pandas as pd


def validate_packaged_model(
    model_path: Path,
    input_path: Path,
    expected_path: Path,
    result_path: Path,
):

    inputs = pd.read_json(
        input_path,
        orient="records",
    )

    expected = pd.read_json(
        expected_path,
        orient="records",
        dtype={
            "model_version": str
        },
    )

    model = mlflow.pyfunc.load_model(
        str(model_path)
    )

    actual = model.predict(inputs)

    assert list(actual.columns) == list(
        expected.columns
    )

    assert len(actual) == len(expected)

    np.testing.assert_allclose(

        actual["churn_probability"],

        expected["churn_probability"],

        rtol=0,

        atol=1e-12,
    )

    np.testing.assert_allclose(

        actual["classification_threshold"],

        expected["classification_threshold"],

        rtol=0,

        atol=1e-12,
    )

    for column in [

        "predicted_churn",

        "prediction_label",

        "model_version",
    ]:

        assert (
            actual[column].tolist()
            == expected[column].tolist()
        ), f"Prediction mismatch: {column}"

    expected_classes = (

        actual["churn_probability"]
        >= actual["classification_threshold"]

    ).astype(int)

    assert (
        actual["predicted_churn"]
        == expected_classes
    ).all()

    maximum_difference = float(

        np.max(

            np.abs(

                actual["churn_probability"]

                - expected["churn_probability"]
            )
        )
    )

    result = {

        "status": "passed",

        "records_validated": len(actual),

        "maximum_probability_difference":
            maximum_difference,

        "classification_parity": True,

        "threshold_parity": True,

        "model_version_parity": True,

        "python_executable": sys.executable,

        "mlflow_version": mlflow.__version__,

        "model_version": str(
            actual["model_version"].iloc[0]
        ),

        "classification_threshold": float(
            actual["classification_threshold"].iloc[0]
        ),
    }

    result_path.write_text(

        json.dumps(
            result,
            indent=4,
        ),

        encoding="utf-8",
    )

    print(actual.to_string(index=False))

    print()

    print(json.dumps(result, indent=4))

    print()

    print(
        "PASS: Independent environment prediction parity."
    )


def main():

    parser = argparse.ArgumentParser(

        description=(
            "Validate an independently loaded "
            "MLflow model package."
        )
    )

    parser.add_argument(
        "--model",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--inputs",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--expected",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--result",
        type=Path,
        required=True,
    )

    arguments = parser.parse_args()

    validate_packaged_model(

        model_path=arguments.model,

        input_path=arguments.inputs,

        expected_path=arguments.expected,

        result_path=arguments.result,
    )


if __name__ == "__main__":

    main()