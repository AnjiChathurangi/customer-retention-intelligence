"""Import historical Telco customer data into PostgreSQL."""

from decimal import Decimal
from pathlib import Path

import pandas as pd

from sqlalchemy import text

from src.database.connection import session_scope

from src.database.feature_mapping import (
    FEATURE_COLUMN_MAPPING,
)

from src.database.repositories.customer_repository import (
    CustomerRepository,
)

from src.database.repositories.snapshot_repository import (
    SnapshotRepository,
)

from src.preprocessing import RAW_FEATURES


DATA_SOURCE = "telco_customer_churn_v1"

EXPECTED_PARTITION_COUNTS = {
    "train": 5634,
    "test": 1409,
}

TARGET_MAPPING = {
    "No": False,
    "Yes": True,
}

BATCH_SIZE = 1000

# Shared transaction lock for this ingestion operation.
INGESTION_LOCK_ID = 70435634


def load_customer_dataset(
    train_path: Path,
    test_path: Path,
):
    """Load and validate the original dataset partitions."""

    frames = []

    expected_columns = {
        "customerID",
        "Churn",
        *RAW_FEATURES,
    }

    for partition, path in [
        ("train", train_path),
        ("test", test_path),
    ]:

        frame = pd.read_csv(
            path,
            dtype=str,
            keep_default_na=False,
        )

        if set(frame.columns) != expected_columns:
            raise ValueError(
                f"Unexpected columns in {partition} dataset."
            )

        if len(frame) != EXPECTED_PARTITION_COUNTS[partition]:
            raise ValueError(
                f"Unexpected record count in {partition}."
            )

        frame["dataset_partition"] = partition

        frames.append(frame)

    dataset = pd.concat(
        frames,
        ignore_index=True,
    )

    identifiers = dataset["customerID"]

    if identifiers.str.strip().eq("").any():
        raise ValueError("Empty customer identifiers.")

    if identifiers.duplicated().any():
        raise ValueError("Duplicate customer identifiers.")

    if not dataset["Churn"].isin(TARGET_MAPPING).all():
        raise ValueError("Invalid churn labels.")

    if dataset["Churn"].value_counts().to_dict() != {
        "No": 5174,
        "Yes": 1869,
    }:
        raise ValueError("Unexpected churn distribution.")

    return dataset


def build_snapshot_record(
    row: dict,
    internal_customer_id: int,
):
    """Convert a dataset row into database column values."""

    record = {
        "customer_id": internal_customer_id,
        "data_source": DATA_SOURCE,
        "dataset_partition": row["dataset_partition"],
        "observed_churn": TARGET_MAPPING[row["Churn"]],
        "snapshot_at": None,
    }

    for feature, column in FEATURE_COLUMN_MAPPING.items():

        value = row[feature]

        if feature in {"SeniorCitizen", "tenure"}:

            number = Decimal(str(value))

            if not number.is_finite():
                raise ValueError(f"Invalid {feature}.")

            if number != number.to_integral_value():
                raise ValueError(f"Invalid integer: {feature}.")

            value = int(number)

        elif feature in {"MonthlyCharges", "TotalCharges"}:

            if (
                feature == "TotalCharges"
                and str(value).strip() == ""
            ):
                value = None

            else:
                value = Decimal(str(value))

                if not value.is_finite() or value < 0:
                    raise ValueError(f"Invalid {feature}.")

        elif not str(value).strip():

            raise ValueError(f"Empty category: {feature}.")

        record[column] = value

    if record["senior_citizen"] not in {0, 1}:
        raise ValueError("Invalid SeniorCitizen value.")

    if record["tenure"] < 0:
        raise ValueError("Negative tenure.")

    if (
        record["total_charges"] is None
        and record["tenure"] != 0
    ):
        raise ValueError("Unexpected missing TotalCharges.")

    return record


def iter_batches(records, batch_size=BATCH_SIZE):
    """Yield smaller batches for database insertion."""

    for start in range(0, len(records), batch_size):

        yield records[start:start + batch_size]


def ingest_customer_dataset(
    session_factory,
    train_path: Path,
    test_path: Path,
):
    """Import customer identities and historical snapshots."""

    dataset = load_customer_dataset(
        train_path,
        test_path,
    )

    inserted_customers = 0
    inserted_snapshots = 0
    skipped_snapshots = 0

    with session_scope(session_factory) as session:

        # Prevent simultaneous runs of this ingestion service.
        session.execute(
            text("SELECT pg_advisory_xact_lock(:lock_id)"),
            {"lock_id": INGESTION_LOCK_ID},
        )

        customers = CustomerRepository(session)

        snapshots = SnapshotRepository(session)

        customer_ids = dataset["customerID"].tolist()

        for batch in iter_batches(customer_ids):

            inserted_customers += customers.bulk_create(
                batch
            )

        id_mapping = customers.get_id_mapping()

        existing_snapshots = {}

        for snapshot in snapshots.get_by_source(DATA_SOURCE):

            if snapshot.customer_id in existing_snapshots:

                raise ValueError(
                    "Duplicate historical snapshots detected."
                )

            existing_snapshots[snapshot.customer_id] = (
                snapshot
            )

        pending_records = []

        for row in dataset.to_dict(orient="records"):

            internal_id = id_mapping[row["customerID"]]

            record = build_snapshot_record(
                row,
                internal_id,
            )

            existing = existing_snapshots.get(internal_id)

            if existing is not None:

                matches = all(
                    getattr(existing, column) == value
                    for column, value in record.items()
                )

                if not matches:

                    raise ValueError(
                        "Existing historical snapshot differs "
                        f"for customer {row['customerID']}."
                    )

                skipped_snapshots += 1

                continue

            pending_records.append(record)

        for batch in iter_batches(pending_records):

            inserted_snapshots += snapshots.bulk_create(
                batch
            )

        session.flush()

        total_customers = customers.count()

        total_snapshots = snapshots.count()

    return {
        "source_records": len(dataset),
        "customers_inserted": inserted_customers,
        "snapshots_inserted": inserted_snapshots,
        "snapshots_skipped": skipped_snapshots,
        "total_customers": total_customers,
        "total_snapshots": total_snapshots,
    }