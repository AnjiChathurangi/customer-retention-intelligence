"""Schemas for customer churn explanations."""

from typing import Annotated

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
)

from src.api.config import API_SETTINGS

from src.api.schemas.customer import (
    CustomerFeatures,
)

from src.api.schemas.prediction import (
    PredictionResponse,
)


class ExplanationRequest(BaseModel):

    model_config = ConfigDict(
        extra="forbid"
    )

    customer: CustomerFeatures

    top_n: Annotated[

        int,

        Field(

            ge=1,

            le=API_SETTINGS.max_explanation_top_n,
        ),

    ] = 5


class RiskFactorResponse(BaseModel):

    feature: str

    display_name: str

    feature_value: str

    contribution: float

    direction: str

    suggested_action: str | None


class ExplanationResponse(PredictionResponse):

    explanation_method: str

    explanation_version: str

    reference_log_odds: float

    reference_probability_from_log_odds: float

    calibrated_log_odds: float

    reconstruction_error: float

    all_feature_contributions: dict[str, float]

    risk_increasing_factors: list[RiskFactorResponse]

    risk_decreasing_factors: list[RiskFactorResponse]

    contribution_unit: str


class StoredExplanationResponse(BaseModel):

    model_config = ConfigDict(
        from_attributes=True
    )

    id: int

    prediction_id: int

    feature_name: str

    display_name: str

    feature_value: str | None

    contribution: float

    contribution_unit: str

    direction: str

    suggested_action: str | None

    rank: int | None