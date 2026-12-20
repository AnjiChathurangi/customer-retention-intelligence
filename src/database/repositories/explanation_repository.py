"""Database operations for customer explanations."""

from sqlalchemy import select, insert, func
from sqlalchemy.orm import Session

from src.database.models import PredictionExplanation


class ExplanationRepository:

    def __init__(self, session: Session):
        self.session = session

    def bulk_create(self, records: list[dict]):

        if not records:
            return 0

        self.session.execute(
            insert(PredictionExplanation).execution_options(
                render_nulls=True
            ),
            records,
        )

        return len(records)

    def get_by_prediction(self, prediction_id: int):

        statement = (
            select(PredictionExplanation)
            .where(
                PredictionExplanation.prediction_id
                == prediction_id
            )
            .order_by(
                func.abs(
                    PredictionExplanation.contribution
                ).desc(),
                PredictionExplanation.feature_name,
            )
        )

        return list(
            self.session.scalars(statement)
        )

    def count(self):

        return self.session.scalar(
            select(func.count()).select_from(
                PredictionExplanation
            )
        )