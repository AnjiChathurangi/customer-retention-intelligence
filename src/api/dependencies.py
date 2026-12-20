"""Shared API dependencies."""

from collections.abc import Iterator

from fastapi import Request

from sqlalchemy.orm import Session

from src.prediction import ChurnPredictor

from src.explanation_service import ChurnExplainer

from src.database.prediction_service import (
    DatabasePredictionService,
)

from src.database.retention_service import (
    RetentionService,
)


def get_db_session(
    request: Request,
) -> Iterator[Session]:

    session_factory = (
        request.app.state.session_factory
    )

    with session_factory() as session:

        yield session


def get_predictor(
    request: Request,
) -> ChurnPredictor:

    return request.app.state.predictor


def get_explainer(
    request: Request,
) -> ChurnExplainer:

    return request.app.state.explainer


def get_database_prediction_service(
    request: Request,
) -> DatabasePredictionService:

    return (
        request.app.state
        .database_prediction_service
    )


def get_retention_service(
    request: Request,
) -> RetentionService:

    return request.app.state.retention_service