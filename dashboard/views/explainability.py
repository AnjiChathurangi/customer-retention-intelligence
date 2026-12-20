"""Individual customer explainability dashboard."""

import pandas as pd
import streamlit as st

from dashboard.api_client import (
    RetentionAPIClient,
    APIClientError,
)

from dashboard.components.layout import page_header

from dashboard.components.customer_form import (
    customer_feature_inputs,
    validate_customer_features,
)

from dashboard.components.charts import (
    local_contribution_chart,
    probability_gauge,
)


def render_risk_factors(factors):

    if not factors:

        st.info("No factors in this category.")

        return

    for factor in factors:

        with st.container(border=True):

            st.markdown(
                f"**{factor['display_name']}**"
            )

            st.caption(
                f"Customer value: "
                f"{factor['feature_value']}"
            )

            st.write(
                "SHAP contribution: "
                f"{factor['contribution']:+.4f}"
            )

            action = factor.get(
                "suggested_action"
            )

            if action:

                st.caption(
                    f"Suggested action: {action}"
                )


def render_explanation(result):

    st.divider()

    st.subheader("Customer risk explanation")

    left, right = st.columns([3, 2])

    with left:

        st.plotly_chart(
            probability_gauge(
                result["churn_probability"],
                result["classification_threshold"],
            ),
            width="stretch",
        )

    with right:

        st.metric(
            "Churn probability",
            f"{result['churn_probability']:.2%}",
        )

        st.metric(
            "Predicted class",
            result["prediction_label"],
        )

        st.metric(
            "Reference probability",
            f"{result['reference_probability_from_log_odds']:.2%}",
        )

    st.plotly_chart(
        local_contribution_chart(
            result["all_feature_contributions"]
        ),
        width="stretch",
    )

    st.caption(
        "Positive contributions increase estimated "
        "churn risk. Negative contributions decrease it. "
        "Contributions are expressed in calibrated "
        "log-odds, not probability percentages."
    )

    left, right = st.columns(2)

    with left:

        st.subheader("Risk-increasing factors")

        render_risk_factors(
            result["risk_increasing_factors"]
        )

    with right:

        st.subheader("Risk-decreasing factors")

        render_risk_factors(
            result["risk_decreasing_factors"]
        )

    st.divider()

    with st.expander("All feature contributions"):

        contributions = pd.DataFrame(
            result["all_feature_contributions"].items(),
            columns=[
                "Feature",
                "Contribution",
            ],
        )

        st.dataframe(
            contributions,
            hide_index=True,
            width="stretch",
        )

        st.download_button(
            "Download explanation",
            data=contributions.to_csv(index=False),
            file_name="customer_explanation.csv",
            mime="text/csv",
        )

    with st.expander("Technical explanation information"):

        st.json({
            "model_version":
                result["model_version"],

            "explanation_method":
                result["explanation_method"],

            "explanation_version":
                result["explanation_version"],

            "contribution_unit":
                result["contribution_unit"],

            "reference_log_odds":
                result["reference_log_odds"],

            "calibrated_log_odds":
                result["calibrated_log_odds"],

            "reconstruction_error":
                result["reconstruction_error"],
        })

    st.warning(
        "SHAP explains model behavior, not causation. "
        "Suggested actions require business review "
        "before implementation."
    )


def render():

    page_header(
        "Explainable AI",
        "Understand individual churn predictions "
        "and identify potential retention actions.",
    )

    api = RetentionAPIClient()

    mode = st.radio(
        "Customer source",
        options=[
            "Latest prediction",
            "Selected customer",
            "Manual input",
        ],
        horizontal=True,
    )

    with st.form("explanation_form"):

        top_n = st.slider(
            "Number of factors per direction",
            min_value=1,
            max_value=10,
            value=5,
        )

        if mode == "Latest prediction":

            prediction = st.session_state.get(
                "latest_prediction"
            )

            customer = (
                prediction["features"]
                if prediction
                else None
            )

        elif mode == "Selected customer":

            customer = st.session_state.get(
                "selected_customer_features"
            )

        else:

            customer = customer_feature_inputs(
                key_prefix="explanation_manual",
            )

        if customer is None:

            st.info(
                "No customer available. Generate a "
                "prediction or select a customer first."
            )

        elif mode != "Manual input":

            st.dataframe(
                pd.DataFrame(
                    customer.items(),
                    columns=["Feature", "Value"],
                ).astype(str),
                hide_index=True,
                width="stretch",
            )

        submitted = st.form_submit_button(
            "Generate explanation",
            type="primary",
            disabled=customer is None,
        )

    if submitted and customer is not None:

        st.session_state.pop(
            "latest_explanation",
            None,
        )

        errors = validate_customer_features(customer)

        if errors:

            for error in errors:

                st.error(error)

        else:

            try:

                with st.spinner(
                    "Generating SHAP explanation..."
                ):

                    result = api.explain_customer(
                        customer=customer,
                        top_n=top_n,
                    )

                st.session_state["latest_explanation"] = {
                    "customer": customer.copy(),
                    "top_n": top_n,
                    "mode": mode,
                    "result": result,
                }

            except APIClientError as exc:

                st.error(str(exc))

    saved = st.session_state.get(
        "latest_explanation"
    )

    if (
        saved
        and saved["customer"] == customer
        and saved["top_n"] == top_n
        and saved["mode"] == mode
    ):

        render_explanation(
            saved["result"]
        )