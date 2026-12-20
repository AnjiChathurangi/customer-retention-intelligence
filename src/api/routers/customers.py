"""Customer retrieval and history endpoints."""

from typing import Annotated

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Path,
    Query,
)

from sqlalchemy import select

from sqlalchemy.orm import Session

from src.api.config import API_SETTINGS

from src.api.dependencies import get_db_session

from src.api.schemas.customer import (
    CustomerResponse,
    CustomerListResponse,
    CustomerSnapshotResponse,
    CustomerDetailResponse,
)

from src.database.models import CustomerSnapshot

from src.database.feature_mapping import (
    snapshot_to_model_input,
)

from src.database.repositories.customer_repository import (
    CustomerRepository,
)

from src.database.repositories.snapshot_repository import (
    SnapshotRepository,
)


router = APIRouter(

    prefix="/customers",

    tags=["Customers"],
)


DatabaseSession = Annotated[
    Session,
    Depends(get_db_session),
]


CustomerID = Annotated[
    int,
    Path(gt=0),
]


def serialize_snapshot(snapshot):

    features = snapshot_to_model_input(
        snapshot
    )

    if snapshot.total_charges is None:

        features["TotalCharges"] = None

    return CustomerSnapshotResponse(

        id=snapshot.id,

        customer_id=snapshot.customer_id,

        snapshot_at=snapshot.snapshot_at,

        data_source=snapshot.data_source,

        created_at=snapshot.created_at,

        features=features,
    )


@router.get(
    "",
    response_model=CustomerListResponse,
)
def list_customers(

    session: DatabaseSession,

    offset: Annotated[
        int,
        Query(ge=0),
    ] = 0,

    limit: Annotated[
        int,
        Query(
            ge=1,
            le=API_SETTINGS.max_page_size,
        ),
    ] = 20,
):

    repository = CustomerRepository(session)

    customers = repository.get_all(

        offset=offset,

        limit=limit,
    )

    return CustomerListResponse(

        total=repository.count(),

        offset=offset,

        limit=limit,

        customers=[

            CustomerResponse.model_validate(customer)

            for customer in customers
        ],
    )


@router.get(
    "/{customer_id}",
    response_model=CustomerDetailResponse,
)
def get_customer(

    customer_id: CustomerID,

    session: DatabaseSession,
):

    customer = CustomerRepository(
        session
    ).get_by_id(customer_id)

    if customer is None:

        raise HTTPException(

            status_code=404,

            detail="Customer not found.",
        )

    snapshot = SnapshotRepository(
        session
    ).get_latest(customer_id)

    return CustomerDetailResponse(

        **CustomerResponse.model_validate(
            customer
        ).model_dump(),

        latest_snapshot=(

            serialize_snapshot(snapshot)

            if snapshot is not None

            else None
        ),
    )


@router.get(
    "/{customer_id}/snapshots",
    response_model=list[CustomerSnapshotResponse],
)
def get_customer_snapshots(

    customer_id: CustomerID,

    session: DatabaseSession,

    offset: Annotated[
        int,
        Query(ge=0),
    ] = 0,

    limit: Annotated[
        int,
        Query(
            ge=1,
            le=API_SETTINGS.max_page_size,
        ),
    ] = 20,
):

    customer = CustomerRepository(
        session
    ).get_by_id(customer_id)

    if customer is None:

        raise HTTPException(

            status_code=404,

            detail="Customer not found.",
        )

    statement = (

        select(CustomerSnapshot)

        .where(
            CustomerSnapshot.customer_id
            == customer_id
        )

        .order_by(

            CustomerSnapshot.created_at.desc(),

            CustomerSnapshot.id.desc(),
        )

        .offset(offset)

        .limit(limit)
    )

    snapshots = session.scalars(statement).all()

    return [

        serialize_snapshot(snapshot)

        for snapshot in snapshots
    ]