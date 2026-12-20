"""Application health and model information endpoints."""

from fastapi import (
    APIRouter,
    HTTPException,
    Request,
)

from sqlalchemy import text

from sqlalchemy.exc import SQLAlchemyError

from src.api.config import API_SETTINGS


router = APIRouter(

    tags=["System"],
)


@router.get("/health")
def health_check():

    return {

        "status": "healthy",

        "service": API_SETTINGS.title,

        "api_version": API_SETTINGS.version,
    }


@router.get("/ready")
def readiness_check(request: Request):

    try:

        with request.app.state.engine.connect() as connection:

            connection.execute(
                text("SELECT 1")
            ).scalar_one()

    except SQLAlchemyError:

        raise HTTPException(

            status_code=503,

            detail="Database is unavailable.",
        )

    return {

        "status": "ready",

        "database": "connected",

        "model": "loaded",

        "explainer": "loaded",
    }


@router.get("/model/info")
def model_information(request: Request):

    predictor = request.app.state.predictor

    explainer = request.app.state.explainer

    return {

        "model_name":
            predictor.metadata["model_name"],

        "model_version":
            predictor.model_version,

        "classification_threshold":
            predictor.threshold,

        "feature_set":
            predictor.metadata["feature_set"],

        "raw_feature_count":
            len(predictor.feature_names),

        "raw_features":
            predictor.feature_names,

        "explanation_method":
            explainer.explanation_method,

        "explanation_version":
            explainer.explanation_version,
    }