"""Customer Retention Intelligence FastAPI application."""

from contextlib import asynccontextmanager

import logging

import os

from fastapi import Request
from fastapi.responses import JSONResponse

from threading import Lock

from fastapi import FastAPI

from src.api.config import API_SETTINGS

from src.api.errors import register_exception_handlers

from src.api.routers import (

    health,

    customers,

    predictions,

    explanations,

    analytics,

    retention,
)

from src.prediction import ChurnPredictor

from src.database.config import (
    load_database_settings,
)

from src.database.connection import (
    create_database_engine,
    create_session_factory,
    check_database_connection,
)

from src.database.prediction_service import (
    DatabasePredictionService,
)

from src.database.retention_service import (
    RetentionService,
)


logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):

    """Initialize and release shared application resources."""

    logger.info(
        "Initializing customer retention API."
    )

    settings = load_database_settings(

        role="application"
    )

    engine = create_database_engine(settings)

    try:

        database_information = (
            check_database_connection(engine)
        )

        if (

            database_information["database"]
            != settings.database

            or database_information["connected_role"]
            != settings.username
        ):

            raise RuntimeError(

                "Unexpected database connection identity."
            )

        session_factory = create_session_factory(
            engine
        )

        predictor = ChurnPredictor()

        database_prediction_service = (
            DatabasePredictionService(

                session_factory=session_factory,

                predictor=predictor,
            )
        )

        explainer = (
            database_prediction_service.explainer
        )

        retention_service = RetentionService(
            session_factory
        )

        app.state.engine = engine

        app.state.session_factory = session_factory

        app.state.predictor = predictor

        app.state.explainer = explainer

        app.state.database_prediction_service = (
            database_prediction_service
        )

        app.state.retention_service = (
            retention_service
        )

        logger.info(
            "API resources initialized successfully."
        )

        app.state.inference_lock = Lock()

        yield

    finally:

        engine.dispose()

        logger.info(
            "API database connections released."
        )


def create_app() -> FastAPI:

    """Application factory."""

    application = FastAPI(

        title=API_SETTINGS.title,

        description=API_SETTINGS.description,

        version=API_SETTINGS.version,

        lifespan=lifespan,

        debug=False,
    )

    register_exception_handlers(application)

    if os.getenv("RETENTION_DEMO_MODE", "0") == "1":

        stateless_endpoints = {
            f"{API_SETTINGS.api_prefix}/predictions/single",
            f"{API_SETTINGS.api_prefix}/predictions/batch",
            f"{API_SETTINGS.api_prefix}/explanations/single",
        }

        @application.middleware("http")
        async def protect_demo_database(
            request: Request,
            call_next,
        ):

            read_only_request = request.method in {
                "GET", "HEAD", "OPTIONS"
            }

            stateless_request = (
                request.method == "POST"
                and request.url.path in stateless_endpoints
            )

            if not (
                read_only_request or stateless_request
            ):

                return JSONResponse(
                    status_code=403,
                    content={
                        "detail": (
                            "Persistent database changes "
                            "are disabled in the public "
                            "demonstration."
                        )
                    },
                )

            return await call_next(request)



    for router_module in [

        health,

        customers,

        predictions,

        explanations,

        analytics,

        retention,
    ]:

        application.include_router(

            router_module.router,

            prefix=API_SETTINGS.api_prefix,
        )

    @application.get(
        "/",
        tags=["System"],
    )
    def root():

        return {

            "service": API_SETTINGS.title,

            "version": API_SETTINGS.version,

            "documentation": "/docs",

            "health":
                f"{API_SETTINGS.api_prefix}/health",
        }

    return application


app = create_app()