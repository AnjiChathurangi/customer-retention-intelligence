"""Customer Retention Intelligence dashboard entry point."""

import os
import sys

from pathlib import Path

import streamlit as st


PROJECT_ROOT = str(
    Path(__file__).resolve().parents[1]
)

if PROJECT_ROOT not in sys.path:

    sys.path.insert(0, PROJECT_ROOT)


try:

    st.secrets.get("RETENTION_EMBEDDED_API")

except FileNotFoundError:

    pass

from dashboard.config import DASHBOARD_SETTINGS

from dashboard.components.layout import (
    page_header,
    render_sidebar,
)


from dashboard.views.overview import (
    render as overview_page,
)

from dashboard.views.customers import (
    render as customers_page,
)

from dashboard.views.risk_analytics import (
    render as risk_analytics_page,
)

from dashboard.views.prediction import (
    render as prediction_page,
)

from dashboard.views.explainability import (
    render as explainability_page,
)

from dashboard.views.retention import (
    render as retention_page,
)


st.set_page_config(
    page_title=DASHBOARD_SETTINGS.app_title,
    page_icon=DASHBOARD_SETTINGS.app_icon,
    layout="wide",
    initial_sidebar_state="expanded",
)


navigation = st.navigation({

    "Business Intelligence": [

        st.Page(
            overview_page,
            title="Executive Overview",
            icon=":material/dashboard:",
            url_path="overview",
            default=True,
        ),

        st.Page(
            customers_page,
            title="Customer Explorer",
            icon=":material/groups:",
            url_path="customers",
        ),

        st.Page(
            risk_analytics_page,
            title="Risk Analytics",
            icon=":material/analytics:",
            url_path="risk-analytics",
        ),
    ],

    "Machine Learning": [

        st.Page(
            prediction_page,
            title="Churn Prediction",
            icon=":material/psychology:",
            url_path="prediction",
        ),

        st.Page(
            explainability_page,
            title="Explainable AI",
            icon=":material/insights:",
            url_path="explainability",
        ),
    ],

    "Business Decision": [

        st.Page(
            retention_page,
            title="Retention Campaigns",
            icon=":material/campaign:",
            url_path="retention",
        ),
    ],
})


render_sidebar()

if os.getenv("RETENTION_DEMO_MODE") == "1":

    st.info(
        "Portfolio demonstration: All displayed "
        "customer records and observed churn labels "
        "are synthetic. Financial results are "
        "simulations. Database writes are disabled. "
        "Please use fictional data for predictions."
    )

navigation.run()