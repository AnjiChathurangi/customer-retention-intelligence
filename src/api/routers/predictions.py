"""Customer churn prediction endpoints."""

from typing import Annotated

import pandas as pd

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Path,
    Request,
    status,
)

from sqlalchemy.orm import Session

from src.api.dependencies import (
    get_db_session,
    get_predictor,
    get_database_prediction_service,
)

from src.api.schemas.customer import (
    CustomerFeatures,
)

from src.api.schemas.prediction import (
    PredictionResponse,
    BatchPredictionRequest,
    BatchPredictionResponse,
    StoredPredictionRequest,
    StoredPredictionResponse,
    PredictionRecordResponse,
)

from src.prediction import ChurnPredictor

from src.database.prediction_service import (
    DatabasePredictionService,
)

from src.database.repositories.snapshot_repository import (
    SnapshotRepository,
)

from src.database.repositories.prediction_repository import (
    PredictionRepository,
)


router = APIRouter(

    prefix="/predictions",

    tags=["Predictions"],
)


DatabaseSession = Annotated[
    Session,
    Depends(get_db_session),
]


Predictor = Annotated[
    ChurnPredictor,
    Depends(get_predictor),
]


DatabasePredictor = Annotated[
    DatabasePredictionService,
    Depends(get_database_prediction_service),
]


@router.post(
    "/single",
    response_model=PredictionResponse,
)
def predict_single(

    customer: CustomerFeatures,

    predictor: Predictor,

    request: Request,
):

    with request.app.state.inference_lock:

        result = predictor.predict_customer(
            customer.model_dump()
        )

    return result


@router.post(
    "/batch",
    response_model=BatchPredictionResponse,
)
def predict_batch(

    payload: BatchPredictionRequest,

    predictor: Predictor,

    request: Request,
):

    customer_data = pd.DataFrame([

        customer.model_dump()

        for customer in payload.customers
    ])

    with request.app.state.inference_lock:

        predictions = predictor.predict_batch(
            customer_data
        )

    return {

        "total_customers":
            len(predictions),

        "predicted_churners":
            int(
                predictions["predicted_churn"].sum()
            ),

        "predicted_non_churners":
            int(
                (
                    predictions["predicted_churn"] == 0
                ).sum()
            ),

        "model_version":
            predictor.model_version,

        "predictions":
            predictions.to_dict(
                orient="records"
            ),
    }


@router.post(

    "/stored",

    response_model=StoredPredictionResponse,

    status_code=status.HTTP_201_CREATED,
)
def predict_stored_customer(

    payload: StoredPredictionRequest,

    session: DatabaseSession,

    service: DatabasePredictor,

    request: Request,
):

    snapshot = SnapshotRepository(
        session
    ).get_by_id(payload.snapshot_id)

    if snapshot is None:

        raise HTTPException(

            status_code=404,

            detail="Customer snapshot not found.",
        )

    with request.app.state.inference_lock:

        result = service.predict_customer(

            snapshot_id=payload.snapshot_id,

            include_explanations=(
                payload.include_explanations
            ),
        )

    return result


@router.get(

    "/{prediction_id}",

    response_model=PredictionRecordResponse,
)
def get_prediction(

    prediction_id: Annotated[
        int,
        Path(gt=0),
    ],

    session: DatabaseSession,
):

    prediction = PredictionRepository(
        session
    ).get_by_id(prediction_id)

    if prediction is None:

        raise HTTPException(

            status_code=404,

            detail="Prediction not found.",
        )

    return prediction