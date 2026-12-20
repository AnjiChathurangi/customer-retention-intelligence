"""Business intelligence and customer risk endpoints."""

from typing import Annotated

import pandas as pd

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Path,
    Query,
)

from sqlalchemy import select, func

from src.api.config import API_SETTINGS

from sqlalchemy.orm import Session

from src.api.dependencies import get_db_session

from src.database.models import PredictionBatch

from src.database.analytics import (
    get_customer_overview,
    get_batch_overview,
    get_high_risk_customers,
    get_batch_risk_factors,
)


router = APIRouter(

    prefix="/analytics",

    tags=["Analytics"],
)


DatabaseSession = Annotated[
    Session,
    Depends(get_db_session),
]


def require_batch(session, batch_id):

    batch = session.get(
        PredictionBatch,
        batch_id,
    )

    if batch is None:

        raise HTTPException(

            status_code=404,

            detail="Prediction batch not found.",
        )

    return batch


def dataframe_records(dataframe):

    return (

        dataframe.astype(object)

        .where(
            pd.notna(dataframe),
            None,
        )

        .to_dict(orient="records")
    )


@router.get("/overview")
def customer_overview(
    session: DatabaseSession,
):

    return get_customer_overview(
        session
    )

@router.get("/batches")
def list_prediction_batches(
    session: DatabaseSession,

    offset: Annotated[
        int,
        Query(ge=0),
    ] = 0,

    limit: Annotated[
        int,
        Query(ge=1, le=API_SETTINGS.max_page_size),
    ] = 100,
):

    condition = PredictionBatch.status == "completed"

    statement = (
        select(PredictionBatch)
        .where(condition)
        .order_by(PredictionBatch.id.desc())
        .offset(offset)
        .limit(limit)
    )

    batches = session.scalars(statement).all()

    total = session.scalar(
        select(func.count())
        .select_from(PredictionBatch)
        .where(condition)
    )

    return {
        "total": total,
        "offset": offset,
        "limit": limit,
        "batches": [
            {
                "id": batch.id,
                "batch_name": batch.batch_name,
                "status": batch.status,
                "model_version": batch.model_version,
                "total_records": batch.total_records,
                "successful_records": batch.successful_records,
                "created_at": batch.created_at,
            }
            for batch in batches
        ],
    }

@router.get("/batches/{batch_id}")
def batch_overview(

    batch_id: Annotated[
        int,
        Path(gt=0),
    ],

    session: DatabaseSession,
):

    require_batch(
        session,
        batch_id,
    )

    return get_batch_overview(

        session,

        batch_id,
    )


@router.get("/high-risk")
def high_risk_customers(

    session: DatabaseSession,

    batch_id: Annotated[
        int,
        Query(gt=0),
    ],

    minimum_probability: Annotated[
        float,
        Query(ge=0, le=1),
    ] = 0.35,

    limit: Annotated[
        int,
        Query(ge=1, le=100),
    ] = 20,
):

    require_batch(
        session,
        batch_id,
    )

    results = get_high_risk_customers(

        session,

        batch_id=batch_id,

        minimum_probability=minimum_probability,

        limit=limit,
    )

    return dataframe_records(results)


@router.get("/risk-factors")
def risk_factors(

    session: DatabaseSession,

    batch_id: Annotated[
        int,
        Query(gt=0),
    ],
):

    require_batch(
        session,
        batch_id,
    )

    results = get_batch_risk_factors(

        session,

        batch_id,
    )

    return dataframe_records(results)