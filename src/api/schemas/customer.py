"""Customer input schemas for API validation."""

from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    model_validator,
)

from datetime import datetime

CategoryValue = Annotated[

    str,

    StringConstraints(

        strip_whitespace=True,

        min_length=1,

        max_length=50,
    ),
]


NonNegativeNumber = Annotated[

    float,

    Field(

        ge=0,

        allow_inf_nan=False,
    ),
]


class CustomerFeatures(BaseModel):

    """Raw customer features required by the model."""

    model_config = ConfigDict(

        extra="forbid",

        strict=True,
    )

    gender: CategoryValue

    SeniorCitizen: Literal[0, 1]

    Partner: CategoryValue

    Dependents: CategoryValue

    tenure: Annotated[

        int,

        Field(ge=0, le=2147483647),
    ]

    PhoneService: CategoryValue

    MultipleLines: CategoryValue

    InternetService: CategoryValue

    OnlineSecurity: CategoryValue

    OnlineBackup: CategoryValue

    DeviceProtection: CategoryValue

    TechSupport: CategoryValue

    StreamingTV: CategoryValue

    StreamingMovies: CategoryValue

    Contract: CategoryValue

    PaperlessBilling: CategoryValue

    PaymentMethod: CategoryValue

    MonthlyCharges: NonNegativeNumber

    TotalCharges: NonNegativeNumber | None

    @model_validator(mode="after")
    def validate_total_charges(self) -> Self:

        if (

            self.TotalCharges is None

            and self.tenure != 0
        ):

            raise ValueError(

                "TotalCharges can be null only "
                "when tenure is zero."
            )

        return self


class CustomerResponse(BaseModel):

    model_config = ConfigDict(
        from_attributes=True
    )

    id: int

    customer_id: str

    created_at: datetime

    updated_at: datetime


class CustomerListResponse(BaseModel):

    total: int

    offset: int

    limit: int

    customers: list[CustomerResponse]


class CustomerSnapshotResponse(BaseModel):

    id: int

    customer_id: int

    snapshot_at: datetime | None

    data_source: str

    created_at: datetime

    features: CustomerFeatures


class CustomerDetailResponse(CustomerResponse):

    latest_snapshot: CustomerSnapshotResponse | None