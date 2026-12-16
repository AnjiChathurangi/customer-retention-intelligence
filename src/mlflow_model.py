"""MLflow PyFunc wrapper for customer churn inference."""

import mlflow.pyfunc

import pandas as pd

from pathlib import Path

from importlib.metadata import version

from src.prediction import ChurnPredictor


class ChurnPyFuncModel(
    mlflow.pyfunc.PythonModel
):
    """Expose the existing churn inference service."""

    def load_context(self, context):
        """Load packaged model artifacts."""

        self.predictor = ChurnPredictor(
            model_path=context.artifacts[
                "churn_model"
            ],
            metadata_path=context.artifacts[
                "model_metadata"
            ],
        )

    def predict(
        self,
        context,
        model_input: pd.DataFrame,
        params=None,
    ) -> pd.DataFrame:
        """Generate production churn predictions."""

        return self.predictor.predict_batch(
            model_input
        )


INFERENCE_PACKAGES = (

    "mlflow",

    "cloudpickle",

    "scikit-learn",

    "numpy",

    "pandas",

    "scipy",

    "joblib",

    "optuna",
)


def build_inference_requirements() -> list[str]:
    """Return pinned inference dependencies."""

    return [

        f"{package}=={version(package)}"

        for package in INFERENCE_PACKAGES
    ]


def build_model_artifacts(
    model_path,
    metadata_path,
) -> dict[str, str]:
    """Validate and resolve model artifact paths."""

    paths = {

        "churn_model": Path(model_path),

        "model_metadata": Path(metadata_path),
    }

    for name, path in paths.items():

        if not path.is_file():

            raise FileNotFoundError(
                f"Missing artifact {name}: {path}"
            )

    return {

        name: str(path.resolve())

        for name, path in paths.items()
    }

