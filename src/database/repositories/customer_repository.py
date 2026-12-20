"""Database operations for customer identities."""

from sqlalchemy import select, func
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from src.database.models import Customer


class CustomerRepository:

    def __init__(self, session: Session):

        self.session = session

    def get_by_id(self, customer_id: int):

        return self.session.get(Customer, customer_id)

    def get_by_external_id(self, customer_id: str):

        statement = select(Customer).where(
            Customer.customer_id == customer_id
        )

        return self.session.scalar(statement)

    def get_all(self, offset: int = 0, limit: int = 100):

        if offset < 0 or not 1 <= limit <= 1000:
            raise ValueError("Invalid pagination parameters.")

        statement = (
            select(Customer)
            .order_by(Customer.id)
            .offset(offset)
            .limit(limit)
        )

        return list(self.session.scalars(statement))

    def count(self):

        return self.session.scalar(
            select(func.count()).select_from(Customer)
        )

    def bulk_create(self, customer_ids: list[str]):

        if not customer_ids:
            return 0

        statement = (
            insert(Customer)
            .values([
                {"customer_id": customer_id}
                for customer_id in customer_ids
            ])
            .on_conflict_do_nothing(
                index_elements=["customer_id"]
            )
            .returning(Customer.id)
        )

        inserted_ids = self.session.scalars(
            statement
        ).all()

        return len(inserted_ids)

    def get_id_mapping(self):

        statement = select(
            Customer.customer_id,
            Customer.id,
        )

        return dict(
            self.session.execute(statement).all()
        )