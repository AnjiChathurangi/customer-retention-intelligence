"""PostgreSQL integration tests for customer ingestion."""

from uuid import uuid4

import pandas as pd
import pytest

from sqlalchemy import select, func
from sqlalchemy.orm import sessionmaker

from src.database import ingestion

from src.database.models import (
    Customer,
    CustomerSnapshot,
)


pytestmark = pytest.mark.integration


@pytest.fixture
def ingestion_context(
    db_session,
    monkeypatch,
    tmp_path,
):

    records = []

    for index in range(3):

        records.append({
            "customerID": (
                f"TEST-{uuid4().hex}"
            ),
            "gender": "Female",
            "SeniorCitizen": "0",
            "Partner": "No",
            "Dependents": "No",
            "tenure": "12",
            "PhoneService": "Yes",
            "MultipleLines": "No",
            "InternetService": "Fiber optic",
            "OnlineSecurity": "No",
            "OnlineBackup": "Yes",
            "DeviceProtection": "No",
            "TechSupport": "No",
            "StreamingTV": "Yes",
            "StreamingMovies": "No",
            "Contract": "Month-to-month",
            "PaperlessBilling": "Yes",
            "PaymentMethod": "Electronic check",
            "MonthlyCharges": "85.50",
            "TotalCharges": "1026.00",
            "Churn": (
                "Yes" if index == 0 else "No"
            ),
            "dataset_partition": (
                "train" if index < 2 else "test"
            ),
        })

    dataset = pd.DataFrame(records)

    source = f"test_ingestion_{uuid4().hex}"

    monkeypatch.setattr(
        ingestion,
        "DATA_SOURCE",
        source,
    )

    monkeypatch.setattr(
        ingestion,
        "load_customer_dataset",
        lambda *args: dataset.copy(deep=True),
    )

    connection = db_session.get_bind()

    factory = sessionmaker(
        bind=connection,
        autoflush=False,
        expire_on_commit=False,
        join_transaction_mode="create_savepoint",
    )

    def run():

        return ingestion.ingest_customer_dataset(
            factory,
            tmp_path / "train.csv",
            tmp_path / "test.csv",
        )

    return {
        "dataset": dataset,
        "source": source,
        "factory": factory,
        "run": run,
    }


def get_counts(context):

    with context["factory"]() as session:

        customer_count = session.scalar(
            select(func.count())
            .select_from(Customer)
            .where(
                Customer.customer_id.in_(
                    context["dataset"][
                        "customerID"
                    ].tolist()
                )
            )
        )

        snapshot_count = session.scalar(
            select(func.count())
            .select_from(CustomerSnapshot)
            .where(
                CustomerSnapshot.data_source
                == context["source"]
            )
        )

    return customer_count, snapshot_count


def test_initial_ingestion(ingestion_context):

    result = ingestion_context["run"]()

    assert result["source_records"] == 3

    assert result["customers_inserted"] == 3

    assert result["snapshots_inserted"] == 3

    assert result["snapshots_skipped"] == 0

    assert get_counts(ingestion_context) == (3, 3)


def test_repeated_ingestion_is_idempotent(
    ingestion_context,
):

    ingestion_context["run"]()

    result = ingestion_context["run"]()

    assert result["customers_inserted"] == 0

    assert result["snapshots_inserted"] == 0

    assert result["snapshots_skipped"] == 3

    assert get_counts(ingestion_context) == (3, 3)


def test_ingestion_preserves_snapshot_values(
    ingestion_context,
):

    ingestion_context["run"]()

    with ingestion_context["factory"]() as session:

        snapshots = session.scalars(
            select(CustomerSnapshot)
            .where(
                CustomerSnapshot.data_source
                == ingestion_context["source"]
            )
        ).all()

        assert len(snapshots) == 3

        assert sum(
            snapshot.observed_churn
            for snapshot in snapshots
        ) == 1

        assert all(
            snapshot.tenure == 12
            for snapshot in snapshots
        )

        assert all(
            snapshot.snapshot_at is None
            for snapshot in snapshots
        )

        assert {
            snapshot.dataset_partition
            for snapshot in snapshots
        } == {"train", "test"}


def test_existing_snapshot_mismatch_rejected(
    ingestion_context,
):

    ingestion_context["run"]()

    ingestion_context["dataset"].loc[
        0, "MonthlyCharges"
    ] = "99.00"

    with pytest.raises(
        ValueError,
        match="Existing historical snapshot differs",
    ):

        ingestion_context["run"]()

    assert get_counts(ingestion_context) == (3, 3)


def test_invalid_snapshot_rolls_back_ingestion(
    ingestion_context,
):

    ingestion_context["dataset"].loc[
        2, "MonthlyCharges"
    ] = "-1"

    with pytest.raises(
        ValueError,
        match="Invalid MonthlyCharges",
    ):

        ingestion_context["run"]()

    assert get_counts(ingestion_context) == (0, 0)


def test_duplicate_historical_snapshots_rejected(
    ingestion_context,
):

    ingestion_context["run"]()

    with ingestion_context["factory"]() as session:

        snapshot = session.scalars(
            select(CustomerSnapshot)
            .where(
                CustomerSnapshot.data_source
                == ingestion_context["source"]
            )
        ).first()

        values = {
            column.name: getattr(
                snapshot,
                column.name,
            )
            for column in (
                CustomerSnapshot.__table__.columns
            )
            if column.name not in {
                "id",
                "created_at",
            }
        }

        session.add(
            CustomerSnapshot(**values)
        )

        session.commit()

    with pytest.raises(
        ValueError,
        match="Duplicate historical snapshots",
    ):

        ingestion_context["run"]()