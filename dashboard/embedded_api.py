"""In-process FastAPI transport for cloud demonstrations."""

import atexit
import os

from contextlib import ExitStack

import anyio
import httpx
import streamlit as st

from anyio.from_thread import start_blocking_portal


class EmbeddedAPI:

    def __init__(self, application):

        self.application = application

        self.resources = ExitStack()

        try:

            self.portal = self.resources.enter_context(
                start_blocking_portal()
            )

            lifespan = (
                application.router.lifespan_context(
                    application
                )
            )

            self.resources.enter_context(
                self.portal.wrap_async_context_manager(
                    lifespan
                )
            )

        except BaseException:

            self.resources.close()

            raise

    async def _request(
        self,
        method,
        url,
        params,
        payload,
        timeout,
    ):

        transport = httpx.ASGITransport(
            app=self.application,
            raise_app_exceptions=False,
        )

        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://embedded-api",
        ) as client:

            with anyio.fail_after(timeout):

                return await client.request(
                    method=method,
                    url=url,
                    params=params,
                    json=payload,
                )

    def request(
        self,
        method,
        url,
        params=None,
        payload=None,
        timeout=60,
    ):

        try:

            return self.portal.call(
                self._request,
                method,
                url,
                params,
                payload,
                timeout,
            )

        except TimeoutError as exc:

            raise httpx.TimeoutException(
                "Embedded API request timed out."
            ) from exc

    def close(self):

        self.resources.close()


@st.cache_resource(show_spinner=False)
def get_embedded_api():

    required_settings = {
        "RETENTION_DEMO_MODE": "1",
        "DB_NAME": "customer_retention_demo",
        "DB_USER": "retention_app",
        "RETENTION_DATA_SOURCE":
            "synthetic_portfolio_demo_v1",
    }

    for key, expected in required_settings.items():

        if os.getenv(key) != expected:

            raise RuntimeError(
                f"Invalid demonstration setting: {key}"
            )

    if not os.getenv("DB_HOST", "").endswith(".neon.tech"):

        raise RuntimeError(
            "A Neon demonstration database is required."
        )

    from src.api.main import create_app

    backend = EmbeddedAPI(create_app())

    atexit.register(backend.close)

    return backend