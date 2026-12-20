"""Customer churn explanation endpoints."""

from typing import Annotated

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Path,
    Request,
)

from sqlalchemy.orm import Session

from src.api.dependencies import (
    get_db_session,
    get_explainer,
)

from src.api.schemas.explanation import (
    ExplanationRequest,
    ExplanationResponse,
    StoredExplanationResponse,
)

from src.explanation_service import ChurnExplainer

from src.database.repositories.prediction_repository import (
    PredictionRepository,
)

from src.database.repositories.explanation_repository import (
    ExplanationRepository,
)


router = APIRouter(
    tags=["Explainability"]
)


DatabaseSession = Annotated[
    Session,
    Depends(get_db_session),
]


Explainer = Annotated[
    ChurnExplainer,
    Depends(get_explainer),
]


@router.post(

    "/explanations/single",

    response_model=ExplanationResponse,
)
def explain_customer(

    payload: ExplanationRequest,

    explainer: Explainer,

    request: Request,
):

    with request.app.state.inference_lock:

        result = explainer.explain_customer(

            customer=payload.customer.model_dump(),

            top_n=payload.top_n,
        )

    return result


@router.get(

    "/predictions/{prediction_id}/explanations",

    response_model=list[StoredExplanationResponse],
)
def get_stored_explanations(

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

    return ExplanationRepository(

        session

    ).get_by_prediction(prediction_id)