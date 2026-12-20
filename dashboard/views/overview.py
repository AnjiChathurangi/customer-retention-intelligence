"""Executive customer retention overview."""

import streamlit as st

import os

from dashboard.api_client import (
    RetentionAPIClient,
    APIClientError,
)

from dashboard.components.layout import page_header

from dashboard.components.charts import (
    churn_distribution_chart,
)

from dashboard.config import DASHBOARD_SETTINGS


@st.cache_data(
    ttl=DASHBOARD_SETTINGS.cache_ttl,
    show_spinner=False,
)
def load_overview(api_base_url):

    api = RetentionAPIClient(
        base_url=api_base_url
    )

    return {
        "overview": api.get_customer_overview(),
        "model": api.get_model_info(),
    }


def render():

    page_header(
        "Executive Overview",
        "Monitor customer population, historical churn "
        "and deployed machine learning information.",
    )

    if st.button("Refresh overview"):

        load_overview.clear()

    try:

        with st.spinner("Loading customer analytics..."):

            data = load_overview(
                DASHBOARD_SETTINGS.api_base_url
            )

    except APIClientError as exc:

        st.error(str(exc))

        return

    overview = data["overview"]
    model = data["model"]

    total = overview["total_customers"]
    churners = overview["observed_churners"]
    non_churners = overview["observed_non_churners"]

    known_outcomes = churners + non_churners

    churn_rate = (
        churners / known_outcomes
        if known_outcomes
        else 0
    )

    average_charges = float(
        overview["average_monthly_charges"] or 0
    )

    average_tenure = float(
        overview["average_tenure"] or 0
    )

    st.subheader("Customer population")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total customers",
        f"{total:,}",
    )

    col2.metric(
        "Historical churn rate",
        f"{churn_rate:.2%}",
    )

    col3.metric(
        "Average monthly charges",
        f"${average_charges:,.2f}",
    )

    col4.metric(
        "Average tenure",
        f"{average_tenure:.1f} months",
    )

    left, right = st.columns([3, 2])

    with left:

        if known_outcomes:

            st.plotly_chart(
                churn_distribution_chart(
                    churners,
                    non_churners,
                ),
                width="stretch",
            )

        else:

            st.info("No historical outcomes available.")

    with right:

        st.subheader("Historical customer outcomes")

        st.metric(
            "Churned customers",
            f"{churners:,}",
        )

        st.metric(
            "Non-churned customers",
            f"{non_churners:,}",
        )

        st.progress(churn_rate)

        st.caption(
            "Historical churn rate among customers "
            "with known outcomes."
        )

    st.divider()

    st.subheader("Deployed machine learning model")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Model version",
        model["model_version"],
    )

    col2.metric(
        "Classification threshold",
        f"{model['classification_threshold']:.0%}",
    )

    col3.metric(
        "Raw features",
        model["raw_feature_count"],
    )

    col4.metric(
        "Explanation version",
        model["explanation_version"],
    )

    with st.expander("Technical model information"):

        st.json(model)

    if os.getenv("RETENTION_DEMO_MODE") == "1":

        st.caption(
            "Source: Synthetic portfolio demonstration "
            "dataset. Customer outcomes are fictional."
        )

    else:

        st.caption(
            "Source: historical Telco customer churn "
            "dataset. Historical outcomes are not live "
            "customer predictions."
        )