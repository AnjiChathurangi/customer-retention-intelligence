"""Populate Neon with reproducible synthetic demonstration data."""

import os

from getpass import getpass

from sqlalchemy import select, func

from scripts.ci.prepare_test_artifacts import (
    generate_synthetic_dataset,
)

from src.data_validation import validate_dataset

from src.database.config import DatabaseSettings

from src.database.connection import (
    create_database_engine,
    create_session_factory,
    check_database_connection,
    session_scope,
)

from src.database.models import (
    PredictionBatch,
    ChurnPrediction,
    PredictionExplanation,
    RetentionCampaign,
    RetentionAction,
)

from src.database.repositories.customer_repository import (
    CustomerRepository,
)

from src.database.repositories.snapshot_repository import (
    SnapshotRepository,
)

from src.database.ingestion import build_snapshot_record

from src.database.prediction_service import (
    DatabasePredictionService,
)

from src.database.retention_service import RetentionService

from src.database.analytics import get_customer_overview


DATABASE = "customer_retention_demo"

DATA_SOURCE = "synthetic_portfolio_demo_v1"

CUSTOMER_COUNT = 300

BATCH_NAME = "Synthetic portfolio demonstration v1"

CAMPAIGN_NAME = "Synthetic retention simulation v1"


def prepare_customers():

    dataset = generate_synthetic_dataset(
        records=CUSTOMER_COUNT,
        random_state=42,
    )

    dataset["customerID"] = [
        f"{index:04d}-DEMOX"
        for index in range(len(dataset))
    ]

    validation = validate_dataset(dataset)

    if not validation["is_valid"]:

        raise ValueError(validation["errors"])

    # These customers were not used to train or
    # evaluate the original production model.
    dataset["dataset_partition"] = None

    return dataset


def insert_customers(factory, dataset):

    with session_scope(factory) as session:

        customers = CustomerRepository(session)

        snapshots = SnapshotRepository(session)

        expected_ids = set(dataset["customerID"])

        existing_ids = set(
            customers.get_id_mapping()
        )

        if not existing_ids.issubset(expected_ids):

            raise RuntimeError(
                "Unexpected customers in demonstration database."
            )

        existing = snapshots.get_by_source(DATA_SOURCE)

        if snapshots.count() != len(existing):

            raise RuntimeError(
                "Non-demo snapshots detected."
            )

        customers.bulk_create(
            dataset["customerID"].tolist()
        )

        mapping = customers.get_id_mapping()

        existing_by_customer = {
            snapshot.customer_id: snapshot
            for snapshot in existing
        }

        if len(existing_by_customer) != len(existing):

            raise RuntimeError(
                "Duplicate demonstration snapshots."
            )

        records = []

        for row in dataset.to_dict(orient="records"):

            internal_id = mapping[row["customerID"]]

            record = build_snapshot_record(
                row,
                internal_id,
            )

            record["data_source"] = DATA_SOURCE

            previous = existing_by_customer.get(internal_id)

            if previous is None:

                records.append(record)

            elif not all(
                getattr(previous, field) == value
                for field, value in record.items()
            ):

                raise RuntimeError(
                    "Existing synthetic snapshot differs."
                )

        snapshots.bulk_create(records)

        snapshot_ids = sorted(
            snapshot.id
            for snapshot in snapshots.get_by_source(
                DATA_SOURCE
            )
        )

        if len(snapshot_ids) != CUSTOMER_COUNT:

            raise RuntimeError(
                "Unexpected snapshot count."
            )

    print(f"PASS: {len(snapshot_ids)} synthetic snapshots.")

    return snapshot_ids


def generate_predictions(factory, snapshot_ids):

    with session_scope(factory) as session:

        batch_id = session.execute(
            select(PredictionBatch.id).where(
                PredictionBatch.batch_name == BATCH_NAME
            )
        ).scalar_one_or_none()

    if batch_id is None:

        service = DatabasePredictionService(factory)

        result = service.predict_batch(
            snapshot_ids=snapshot_ids,
            batch_name=BATCH_NAME,
            include_explanations=True,
            chunk_size=25,
        )

        batch_id = result["batch_id"]

    with session_scope(factory) as session:

        predicted_snapshot_ids = list(
            session.scalars(
                select(ChurnPrediction.snapshot_id).where(
                    ChurnPrediction.batch_id == batch_id
                )
            )
        )

        explanations = session.scalar(
            select(func.count())
            .select_from(PredictionExplanation)
            .join(
                ChurnPrediction,
                PredictionExplanation.prediction_id
                == ChurnPrediction.id,
            )
            .where(
                ChurnPrediction.batch_id == batch_id
            )
        )

        batch = session.get(
            PredictionBatch,
            batch_id,
        )

        if (
            batch.status != "completed"
            or len(predicted_snapshot_ids) != CUSTOMER_COUNT
            or set(predicted_snapshot_ids) != set(snapshot_ids)
            or explanations != CUSTOMER_COUNT * 26
        ):

            raise RuntimeError(
                "Demo prediction validation failed."
            )

    print(f"PASS: {CUSTOMER_COUNT} predictions.")

    print(f"PASS: {explanations} explanations.")

    print(f"Prediction batch ID: {batch_id}")

    return batch_id


def create_campaign(factory, batch_id):

    with session_scope(factory) as session:

        campaign_id = session.execute(
            select(RetentionCampaign.id).where(
                RetentionCampaign.campaign_name
                == CAMPAIGN_NAME
            )
        ).scalar_one_or_none()

    if campaign_id is None:

        service = RetentionService(factory)

        result = service.create_campaign_from_batch(
            batch_id=batch_id,
            campaign_name=CAMPAIGN_NAME,
            churn_loss=300.0,
            contact_cost=10.0,
            success_rate=0.30,
            capacity=0.30,
        )

        campaign_id = result["campaign_id"]

    with session_scope(factory) as session:

        actions = session.scalar(
            select(func.count())
            .select_from(RetentionAction)
            .where(
                RetentionAction.campaign_id == campaign_id
            )
        )

        matching_actions = session.scalar(
            select(func.count())
            .select_from(RetentionAction)
            .join(
                ChurnPrediction,
                RetentionAction.prediction_id
                == ChurnPrediction.id,
            )
            .where(
                RetentionAction.campaign_id == campaign_id,
                ChurnPrediction.batch_id == batch_id,
            )
        )

        if actions > 90 or matching_actions != actions:

            raise RuntimeError(
                "Demo campaign validation failed."
            )

    print(f"PASS: Retention campaign {campaign_id}.")

    print(f"Planned retention actions: {actions}")

    return campaign_id


def main():

    print("SYNTHETIC PORTFOLIO DATA INITIALIZATION\n")

    host = input("Neon hostname: ").strip()

    if (
        not host.lower().endswith(".neon.tech")
        or "-pooler" in host
    ):

        raise ValueError(
            "Direct Neon hostname required."
        )

    password = getpass(
        "retention_app password: "
    )

    os.environ["PGSSLMODE"] = "require"

    os.environ["PGCHANNELBINDING"] = "require"

    os.environ["RETENTION_DATA_SOURCE"] = DATA_SOURCE

    settings = DatabaseSettings(
        host=host,
        port=5432,
        database=DATABASE,
        schema="retention",
        username="retention_app",
        password=password,
    )

    engine = create_database_engine(settings)

    try:

        identity = check_database_connection(engine)

        if (
            identity["database"] != DATABASE
            or identity["connected_role"] != "retention_app"
        ):

            raise RuntimeError(
                "Unexpected database connection."
            )

        factory = create_session_factory(engine)

        dataset = prepare_customers()

        snapshot_ids = insert_customers(
            factory,
            dataset,
        )

        batch_id = generate_predictions(
            factory,
            snapshot_ids,
        )

        create_campaign(
            factory,
            batch_id,
        )

        with session_scope(factory) as session:

            overview = get_customer_overview(session)

        if overview["total_customers"] != CUSTOMER_COUNT:

            raise RuntimeError(
                "Customer analytics validation failed."
            )

        print("\nDEMONSTRATION DATA SUMMARY")

        for key, value in overview.items():

            print(f"{key}: {value}")

        print("\nALL DEMONSTRATION DATA CHECKS PASSED")

    finally:

        engine.dispose()


if __name__ == "__main__":

    main()