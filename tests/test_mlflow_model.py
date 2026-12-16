from types import SimpleNamespace

import pandas as pd
import pytest

import mlflow.pyfunc

from mlflow.models import infer_signature

from pandas.testing import assert_frame_equal

from src.prediction import ChurnPredictor

from src.mlflow_model import (

    ChurnPyFuncModel,

    build_model_artifacts,

    build_inference_requirements,
)

from src.model_config import (

    PROJECT_ROOT,

    FINAL_MODEL_PATH,

    FINAL_METADATA_PATH,
)


@pytest.fixture(scope="module")
def customer_input():

    return pd.DataFrame([{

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

        "MonthlyCharges": 85.50,

        "TotalCharges": 1026.00,
    }])


@pytest.fixture(scope="module")
def predictor():

    return ChurnPredictor()


@pytest.fixture(scope="module")
def wrapper():

    model = ChurnPyFuncModel()

    context = SimpleNamespace(

        artifacts=build_model_artifacts(

            FINAL_MODEL_PATH,

            FINAL_METADATA_PATH,
        )
    )

    model.load_context(context)

    return model


def test_inference_requirements_pinned():

    requirements = (
        build_inference_requirements()
    )

    assert requirements

    assert all(

        "==" in requirement

        for requirement in requirements
    )


def test_model_artifact_paths():

    artifacts = build_model_artifacts(

        FINAL_MODEL_PATH,

        FINAL_METADATA_PATH,
    )

    assert set(artifacts) == {

        "churn_model",

        "model_metadata",
    }


def test_missing_artifact_rejected(
    tmp_path,
):

    with pytest.raises(FileNotFoundError):

        build_model_artifacts(

            tmp_path / "missing.joblib",

            FINAL_METADATA_PATH,
        )


def test_wrapper_prediction_parity(

    wrapper,

    predictor,

    customer_input,
):

    expected = predictor.predict_batch(
        customer_input
    )

    actual = wrapper.predict(
        None,
        customer_input,
    )

    assert_frame_equal(
        expected,
        actual,
        check_exact=True,
    )


def test_wrapper_threshold_preserved(

    wrapper,

    customer_input,
):

    results = wrapper.predict(
        None,
        customer_input,
    )

    assert (

        results["classification_threshold"]
        == 0.35

    ).all()


def test_wrapper_model_version(

    wrapper,

    customer_input,
):

    results = wrapper.predict(
        None,
        customer_input,
    )

    assert (

        results["model_version"]
        == "1.0.0"

    ).all()


def test_wrapper_missing_feature(

    wrapper,

    customer_input,
):

    invalid_input = customer_input.drop(
        columns=["Contract"]
    )

    with pytest.raises(ValueError):

        wrapper.predict(
            None,
            invalid_input,
        )


def test_wrapper_batch_prediction(

    wrapper,

    predictor,

    customer_input,
):

    batch = pd.concat(

        [customer_input] * 3,

        ignore_index=True,
    )

    expected = predictor.predict_batch(
        batch
    )

    actual = wrapper.predict(
        None,
        batch,
    )

    assert_frame_equal(

        expected,

        actual,

        check_exact=True,
    )


def test_serialized_model_prediction_parity(

    tmp_path,

    predictor,

    customer_input,
):

    expected = predictor.predict_batch(
        customer_input
    )

    signature = infer_signature(

        customer_input,

        expected,
    )

    model_path = tmp_path / "mlflow_model"

    mlflow.pyfunc.save_model(

        path=str(model_path),

        python_model=ChurnPyFuncModel(),

        artifacts=build_model_artifacts(

            FINAL_MODEL_PATH,

            FINAL_METADATA_PATH,
        ),

        code_paths=[
            str(PROJECT_ROOT / "src")
        ],

        signature=signature,

        input_example=customer_input,

        pip_requirements=(
            build_inference_requirements()
        ),
    )

    loaded_model = mlflow.pyfunc.load_model(
        str(model_path)
    )

    actual = loaded_model.predict(
        customer_input
    )

    assert_frame_equal(

        expected,

        actual,

        check_exact=True,
    )