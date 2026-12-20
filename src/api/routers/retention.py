"""Customer retention campaign endpoints."""

from typing import Annotated

import math

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Path,
    Query,
    status,
)

from sqlalchemy import select

from sqlalchemy.orm import Session

from src.api.dependencies import (
    get_db_session,
    get_retention_service,
)

from src.api.schemas.retention import (
    CampaignCreateRequest,
    CampaignCreateResponse,
    CampaignResponse,
    RetentionActionResponse,
)

from src.database.models import (
    PredictionBatch,
    RetentionCampaign,
    RetentionAction,
)

from src.database.retention_service import (
    RetentionService,
)

from src.database.repositories.retention_repository import (
    RetentionRepository,
)


router = APIRouter(

    prefix="/retention",

    tags=["Retention Campaigns"],
)


DatabaseSession = Annotated[
    Session,
    Depends(get_db_session),
]


CampaignService = Annotated[
    RetentionService,
    Depends(get_retention_service),
]


def require_campaign(session, campaign_id):

    campaign = RetentionRepository(

        session

    ).get_campaign(campaign_id)

    if campaign is None:

        raise HTTPException(

            status_code=404,

            detail="Retention campaign not found.",
        )

    return campaign


@router.post(

    "/campaigns",

    response_model=CampaignCreateResponse,

    status_code=status.HTTP_201_CREATED,
)
def create_campaign(

    payload: CampaignCreateRequest,

    session: DatabaseSession,

    service: CampaignService,
):

    batch = session.get(

        PredictionBatch,

        payload.batch_id,
    )

    if batch is None:

        raise HTTPException(

            status_code=404,

            detail="Prediction batch not found.",
        )

    if batch.status != "completed":

        raise HTTPException(

            status_code=409,

            detail="Prediction batch is not completed.",
        )

    try:

        return service.create_campaign_from_batch(

            **payload.model_dump()
        )

    except ValueError:

        raise HTTPException(

            status_code=422,

            detail="Campaign creation validation failed.",
        )


@router.get(

    "/campaigns",

    response_model=list[CampaignResponse],
)
def list_campaigns(

    session: DatabaseSession,

    offset: Annotated[
        int,
        Query(ge=0),
    ] = 0,

    limit: Annotated[
        int,
        Query(ge=1, le=100),
    ] = 20,
):

    statement = (

        select(RetentionCampaign)

        .order_by(
            RetentionCampaign.id.desc()
        )

        .offset(offset)

        .limit(limit)
    )

    return list(
        session.scalars(statement)
    )


@router.get(

    "/campaigns/{campaign_id}",

    response_model=CampaignResponse,
)
def get_campaign(

    campaign_id: Annotated[
        int,
        Path(gt=0),
    ],

    session: DatabaseSession,
):

    return require_campaign(

        session,

        campaign_id,
    )


@router.get(

    "/campaigns/{campaign_id}/actions",

    response_model=list[RetentionActionResponse],
)
def get_campaign_actions(

    campaign_id: Annotated[
        int,
        Path(gt=0),
    ],

    session: DatabaseSession,

    offset: Annotated[
        int,
        Query(ge=0),
    ] = 0,

    limit: Annotated[
        int,
        Query(ge=1, le=100),
    ] = 20,
):

    require_campaign(
        session,
        campaign_id,
    )

    statement = (

        select(RetentionAction)

        .where(

            RetentionAction.campaign_id
            == campaign_id
        )

        .order_by(
            RetentionAction.priority_rank
        )

        .offset(offset)

        .limit(limit)
    )

    return list(
        session.scalars(statement)
    )


@router.get(
    "/campaigns/{campaign_id}/evaluation"
)
def evaluate_campaign(

    campaign_id: Annotated[
        int,
        Path(gt=0),
    ],

    batch_id: Annotated[
        int,
        Query(gt=0),
    ],

    session: DatabaseSession,

    service: CampaignService,
):

    require_campaign(
        session,
        campaign_id,
    )

    if session.get(
        PredictionBatch,
        batch_id,
    ) is None:

        raise HTTPException(

            status_code=404,

            detail="Prediction batch not found.",
        )

    try:

        results = service.evaluate_historical_campaign(

            campaign_id=campaign_id,

            batch_id=batch_id,
        )

    except ValueError:

        raise HTTPException(

            status_code=422,

            detail="Historical evaluation is unavailable.",
        )

    return {

        key: (

            None

            if isinstance(value, float)
            and not math.isfinite(value)

            else value
        )

        for key, value in results.items()
    }