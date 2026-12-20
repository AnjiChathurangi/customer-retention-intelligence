"""Reusable dashboard layout components."""

import streamlit as st

from dashboard.api_client import (
    RetentionAPIClient,
    APIClientError,
)

from dashboard.config import DASHBOARD_SETTINGS


@st.cache_data(
    ttl=DASHBOARD_SETTINGS.cache_ttl,
    show_spinner=False,
)
def load_system_status(api_base_url):

    api = RetentionAPIClient(
        base_url=api_base_url
    )

    return {
        "readiness": api.get_readiness(),
        "model": api.get_model_info(),
    }


def page_header(title, description):

    st.title(title)

    st.caption(description)

    st.divider()


def render_sidebar():

    with st.sidebar:

        st.title("Retention Intelligence")

        st.caption(
            "Customer Analytics & Machine Learning"
        )

        st.divider()

        if st.button(
            "Refresh system status",
            width="stretch",
        ):

            load_system_status.clear()

        try:

            system = load_system_status(
                DASHBOARD_SETTINGS.api_base_url
            )

            readiness = system["readiness"]

            model = system["model"]

            if readiness["status"] == "ready":

                st.success("Backend connected")

            else:

                st.warning("Backend not ready")

            st.caption(
                f"Model version: {model['model_version']}"
            )

            st.caption(
                "Classification threshold: "
                f"{model['classification_threshold']:.0%}"
            )

            st.caption(
                "Explanation version: "
                f"{model['explanation_version']}"
            )

        except APIClientError as exc:

            st.error("Backend unavailable")

            st.caption(str(exc))

        st.divider()

        st.caption(
            "Customer Retention Intelligence Platform"
        )

        st.caption("Portfolio Project | Version 1.0.0")