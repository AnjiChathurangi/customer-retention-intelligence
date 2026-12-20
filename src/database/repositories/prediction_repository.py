"""Database operations for churn predictions."""

from sqlalchemy import select, func
from sqlalchemy.orm import Session

from src.database.models import (
    ChurnPrediction,
    PredictionBatch,
)


class PredictionRepository:

    def __init__(self, session: Session):
        self.session = session

    def create_batch(self, **values):

        batch = PredictionBatch(**values)

        self.session.add(batch)
        self.session.flush()

        return batch

    def create_prediction(self, **values):

        prediction = ChurnPrediction(**values)

        self.session.add(prediction)
        self.session.flush()

        return prediction

    def get_by_id(self, prediction_id: int):

        return self.session.get(
            ChurnPrediction,
            prediction_id,
        )

    def get_latest(self, snapshot_id: int):

        statement = (
            select(ChurnPrediction)
            .where(
                ChurnPrediction.snapshot_id == snapshot_id
            )
            .order_by(
                ChurnPrediction.predicted_at.desc(),
                ChurnPrediction.id.desc(),
            )
            .limit(1)
        )

        return self.session.scalar(statement)

    def get_by_batch(self, batch_id: int):

        statement = (
            select(ChurnPrediction)
            .where(
                ChurnPrediction.batch_id == batch_id
            )
            .order_by(ChurnPrediction.id)
        )

        return list(
            self.session.scalars(statement)
        )

    def count(self):

        return self.session.scalar(
            select(func.count()).select_from(
                ChurnPrediction
            )
        )