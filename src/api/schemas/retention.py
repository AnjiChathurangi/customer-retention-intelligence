"""Retention campaign request and response schemas."""

from datetime import datetime

from decimal import Decimal

from typing import Annotated

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
)

from src.model_config import (
    CHURN_LOSS,
    RETENTION_CONTACT_COST,
    RETENTION_SUCCESS_RATE,
    RETENTION_CAPACITY,
)


class CampaignCreateRequest(BaseModel):

    model_config = ConfigDict(

        extra="forbid",

        strict=True,
    )

    batch_id: Annotated[
        int,
        Field(gt=0),
    ]

    campaign_name: Annotated[

        str,

        StringConstraints(

            strip_whitespace=True,

            min_length=1,

            max_length=150,
        ),
    ]

    churn_loss: Annotated[

        float,

        Field(

            ge=0,

            le=9999999999.99,

            allow_inf_nan=False,
        ),

    ] = CHURN_LOSS

    contact_cost: Annotated[

        float,

        Field(

            ge=0,

            le=9999999999.99,

            allow_inf_nan=False,
        ),

    ] = RETENTION_CONTACT_COST

    success_rate: Annotated[

        float,

        Field(ge=0, le=1),

    ] = RETENTION_SUCCESS_RATE

    capacity: Annotated[

        float,

        Field(ge=0, le=1),

    ] = RETENTION_CAPACITY


class CampaignCreateResponse(BaseModel):

    campaign_id: int

    campaign_name: str

    status: str

    batch_id: int

    evaluated_customers: int

    selected_customers: int

    maximum_contacts: int

    estimated_contact_cost: float

    expected_net_benefit: float


class CampaignResponse(BaseModel):

    model_config = ConfigDict(
        from_attributes=True
    )

    id: int

    campaign_name: str

    description: str | None

    status: str

    churn_loss: Decimal

    contact_cost: Decimal

    success_rate: Decimal

    capacity: Decimal

    created_at: datetime


class RetentionActionResponse(BaseModel):

    model_config = ConfigDict(
        from_attributes=True
    )

    id: int

    campaign_id: int

    prediction_id: int

    action_type: str

    status: str

    priority_rank: int

    expected_net_benefit: Decimal

    actual_contact_cost: Decimal | None

    scheduled_at: datetime | None

    executed_at: datetime | None