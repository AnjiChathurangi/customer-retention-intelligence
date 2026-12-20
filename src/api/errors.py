"""Centralized REST API exception handling."""

import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from sqlalchemy.exc import (
    SQLAlchemyError,
    IntegrityError,
    OperationalError,
)

logger = logging.getLogger(__name__)


def register_exception_handlers(app: FastAPI):

    @app.exception_handler(IntegrityError)
    async def handle_integrity_error(
        request: Request,
        exc: IntegrityError,
    ):

        logger.warning(
            "Database integrity conflict: %s",
            request.url.path,
        )

        return JSONResponse(
            status_code=409,
            content={
                "detail": "Database integrity conflict."
            },
        )

    @app.exception_handler(OperationalError)
    async def handle_operational_error(
        request: Request,
        exc: OperationalError,
    ):

        logger.error(
            "Database unavailable: %s",
            request.url.path,
        )

        return JSONResponse(
            status_code=503,
            content={
                "detail": "Database service unavailable."
            },
        )

    @app.exception_handler(SQLAlchemyError)
    async def handle_database_error(
        request: Request,
        exc: SQLAlchemyError,
    ):

        logger.error(
            "Database operation failed: %s",
            request.url.path,
        )

        return JSONResponse(
            status_code=500,
            content={
                "detail": "Database operation failed."
            },
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(
        request: Request,
        exc: Exception,
    ):

        logger.error(
            "Unexpected API error: %s (%s)",
            request.url.path,
            type(exc).__name__,
        )

        return JSONResponse(
            status_code=500,
            content={
                "detail": "Internal server error."
            },
        )