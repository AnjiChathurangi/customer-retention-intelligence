"""Request and response schemas for churn prediction."""

from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
)

from src.api.config import API_SETTINGS

from src.api.schemas.customer import (
    CustomerFeatures,
)

from datetime import datetime

Probability = Annotated[

    float,

    Field(

        ge=0,

        le=1,

        allow_inf_nan=False,
    ),
]


class PredictionResponse(BaseModel):

    """Single customer churn prediction."""

    churn_probability: Probability

    predicted_churn: Literal[0, 1]

    prediction_label: Literal[
        "Churn",
        "No Churn",
    ]

    classification_threshold: Probability

    model_version: str


class BatchPredictionRequest(BaseModel):

    """Multiple customer feature records."""

    model_config = ConfigDict(

        extra="forbid",
    )

    customers: Annotated[

        list[CustomerFeatures],

        Field(

            min_length=1,

            max_length=API_SETTINGS.max_batch_size,
        ),
    ]


class BatchPredictionResponse(BaseModel):

    """Results from a batch prediction request."""

    total_customers: int

    predicted_churners: int

    predicted_non_churners: int

    model_version: str

    predictions: list[PredictionResponse]


class StoredPredictionRequest(BaseModel):

    """Prediction request for an existing snapshot."""

    model_config = ConfigDict(

        extra="forbid",

        strict=True,
    )

    snapshot_id: Annotated[

        int,

        Field(gt=0),
    ]

    include_explanations: bool = True


class StoredPredictionResponse(BaseModel):

    """Result of a persisted customer prediction."""

    batch_id: int

    prediction_id: int

    model_version: str

    explanations_inserted: int

class PredictionRecordResponse(PredictionResponse):

    model_config = ConfigDict(
        from_attributes=True
    )

    id: int

    snapshot_id: int

    batch_id: int | None

    registry_version: str | None

    explanation_method: str | None

    explanation_version: str | None

    predicted_at: datetime