"""Database operations for customer snapshots."""

from sqlalchemy import select, func, insert
from sqlalchemy.orm import Session

from src.database.models import CustomerSnapshot


class SnapshotRepository:

    def __init__(self, session: Session):

        self.session = session

    def get_by_id(self, snapshot_id: int):

        return self.session.get(
            CustomerSnapshot,
            snapshot_id,
        )

    def get_customer_history(self, customer_id: int):

        statement = (
            select(CustomerSnapshot)
            .where(
                CustomerSnapshot.customer_id == customer_id
            )
            .order_by(
                CustomerSnapshot.created_at.desc(),
                CustomerSnapshot.id.desc(),
            )
        )

        return list(self.session.scalars(statement))

    def get_latest(self, customer_id: int):

        statement = (
            select(CustomerSnapshot)
            .where(
                CustomerSnapshot.customer_id == customer_id
            )
            .order_by(
                CustomerSnapshot.created_at.desc(),
                CustomerSnapshot.id.desc(),
            )
            .limit(1)
        )

        return self.session.scalar(statement)

    def count(self):

        return self.session.scalar(
            select(func.count()).select_from(
                CustomerSnapshot
            )
        )

    def get_by_source(self, data_source: str):

        statement = select(CustomerSnapshot).where(
            CustomerSnapshot.data_source == data_source
        )

        return list(self.session.scalars(statement))

    def bulk_create(self, records: list[dict]):

        if not records:
            return 0

        self.session.execute(
            insert(CustomerSnapshot),
            records,
        )

        return len(records)