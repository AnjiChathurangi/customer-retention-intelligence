"""Prediction batch and customer risk analytics."""

import pandas as pd
import streamlit as st

from dashboard.api_client import (
    RetentionAPIClient,
    APIClientError,
)

from dashboard.components.layout import page_header

from dashboard.components.charts import (
    churn_distribution_chart,
    customer_risk_chart,
    feature_importance_chart,
)


def render():

    page_header(
        "Customer Risk Analytics",
        "Identify high-risk customers and understand "
        "the factors influencing predicted churn.",
    )

    api = RetentionAPIClient()

    try:

        batch_result = api.get_prediction_batches()

        batches = batch_result["batches"]

        if not batches:

            st.info("No completed prediction batches.")

            return

        if batch_result["total"] > len(batches):

            st.caption(
                "Showing the 100 most recent "
                "completed batches."
            )

        batch_options = {
            batch["id"]: batch
            for batch in batches
        }

        batch_ids = list(batch_options)

        default_index = max(
            range(len(batch_ids)),
            key=lambda index: batch_options[
                batch_ids[index]
            ]["successful_records"],
        )

        batch_id = st.selectbox(
            "Prediction batch",
            options=batch_ids,
            index=default_index,
            format_func=lambda value: (
                f"#{value} — "
                f"{batch_options[value]['batch_name']} "
                f"({batch_options[value]['successful_records']:,}"
                " records)"
            ),
        )

        batch_id = int(batch_id)

        st.session_state["selected_batch_id"] = batch_id

        overview = api.get_batch_overview(batch_id)

        total = overview["total_predictions"]

        churners = overview["predicted_churners"]

        non_churners = overview["predicted_non_churners"]

        average_probability = float(
            overview["average_churn_probability"] or 0
        )

        predicted_churn_rate = (
            churners / total
            if total
            else 0
        )

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Total predictions",
            f"{total:,}",
        )

        col2.metric(
            "Predicted churners",
            f"{churners:,}",
        )

        col3.metric(
            "Predicted churn rate",
            f"{predicted_churn_rate:.2%}",
        )

        col4.metric(
            "Average churn probability",
            f"{average_probability:.2%}",
        )

        if total:

            st.plotly_chart(
                churn_distribution_chart(
                    churners,
                    non_churners,
                    title="Predicted churn distribution",
                ),
                width="stretch",
            )

        st.divider()

        st.subheader("High-risk customer ranking")

        left, right = st.columns(2)

        with left:

            minimum_probability = st.slider(
                "Minimum churn probability",
                min_value=0.0,
                max_value=1.0,
                value=0.35,
                step=0.05,
                format="%.2f",
            )

        with right:

            limit = st.selectbox(
                "Maximum customers",
                options=[10, 20, 50, 100],
                index=1,
            )

        records = api.get_high_risk_customers(
            batch_id=batch_id,
            minimum_probability=minimum_probability,
            limit=limit,
        )

        risk_df = pd.DataFrame(records)

        st.caption(
            "The probability filter controls the displayed "
            "customers. It does not change the model's "
            "classification threshold."
        )

        if risk_df.empty:

            st.info(
                "No customers match the selected filter."
            )

        else:

            risk_df["churn_probability"] = (
                pd.to_numeric(
                    risk_df["churn_probability"]
                )
            )

            risk_df["monthly_charges"] = (
                pd.to_numeric(
                    risk_df["monthly_charges"]
                )
            )

            risk_df.insert(
                0,
                "risk_rank",
                range(1, len(risk_df) + 1),
            )

            st.plotly_chart(
                customer_risk_chart(
                    risk_df.head(10)
                ),
                width="stretch",
            )

            st.dataframe(
                risk_df,
                hide_index=True,
                width="stretch",
                column_config={
                    "churn_probability":
                        st.column_config.ProgressColumn(
                            "Churn probability",
                            min_value=0,
                            max_value=1,
                            format="percent",
                        ),
                    "monthly_charges":
                        st.column_config.NumberColumn(
                            "Monthly charges",
                            format="$%.2f",
                        ),
                },
            )

            st.caption(
                f"Displaying {len(risk_df)} ranked records."
            )

            st.download_button(
                "Download risk report",
                data=risk_df.to_csv(
                    index=False
                ).encode("utf-8"),
                file_name=f"risk_batch_{batch_id}.csv",
                mime="text/csv",
            )

        st.divider()

        st.subheader("Aggregated risk factors")

        factors = api.get_risk_factors(batch_id)

        factors_df = pd.DataFrame(factors)

        if factors_df.empty:

            st.info(
                "This batch does not contain explanations."
            )

            return

        provenance = (
            factors_df[
                [
                    "explanation_method",
                    "explanation_version",
                ]
            ]
            .drop_duplicates()
            .reset_index(drop=True)
        )

        selected_method = st.selectbox(
            "Explanation method and version",
            options=list(provenance.index),
            format_func=lambda index: (
                f"{provenance.loc[index, 'explanation_method']}"
                " — "
                f"{provenance.loc[index, 'explanation_version']}"
            ),
        )

        method = provenance.loc[
            selected_method,
            "explanation_method",
        ]

        version = provenance.loc[
            selected_method,
            "explanation_version",
        ]

        selected_factors = factors_df[
            (
                factors_df["explanation_method"]
                == method
            )
            &
            (
                factors_df["explanation_version"]
                == version
            )
        ].copy()

        selected_factors[
            "mean_absolute_contribution"
        ] = pd.to_numeric(
            selected_factors[
                "mean_absolute_contribution"
            ]
        )

        selected_factors = selected_factors.sort_values(
            "mean_absolute_contribution",
            ascending=False,
        )

        st.plotly_chart(
            feature_importance_chart(
                selected_factors.head(10)
            ),
            width="stretch",
        )

        st.dataframe(
            selected_factors,
            hide_index=True,
            width="stretch",
        )

        st.caption(
            "Mean absolute SHAP contributions measure "
            "feature influence in calibrated log-odds units. "
            "They are not percentage-point changes in "
            "churn probability or causal effects."
        )

    except APIClientError as exc:

        st.error(str(exc))