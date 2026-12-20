"""Retention campaign planning and evaluation."""

import re

import os

import pandas as pd
import streamlit as st

from dashboard.api_client import (
    RetentionAPIClient,
    APIClientError,
)

from dashboard.components.layout import page_header

from dashboard.components.charts import (
    campaign_cost_chart,
)


def get_campaign_batch_id(campaign):

    description = campaign.get(
        "description"
    ) or ""

    match = re.fullmatch(
        r"Retention plan generated from prediction batch (\d+)\.",
        description,
    )

    return (
        int(match.group(1))
        if match
        else None
    )


def render_creation_result(result):

    st.success(
        f"Campaign #{result['campaign_id']} created."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Evaluated customers",
        result["evaluated_customers"],
    )

    col2.metric(
        "Selected customers",
        result["selected_customers"],
    )

    col3.metric(
        "Maximum contacts",
        result["maximum_contacts"],
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "Estimated contact cost",
        f"${result['estimated_contact_cost']:,.2f}",
    )

    col2.metric(
        "Expected net benefit",
        f"${result['expected_net_benefit']:,.2f}",
    )

    st.caption(
        "Campaign status: draft. "
        "No customers have been contacted."
    )


def render_create_campaign(api):

    st.subheader("Create retention campaign")

    result = api.get_prediction_batches()

    batches = result["batches"]

    if not batches:

        st.info("No completed prediction batches.")

        return

    options = {
        batch["id"]: batch
        for batch in batches
    }

    batch_ids = list(options)

    previous_batch = st.session_state.get(
        "selected_batch_id"
    )

    default_index = (
        batch_ids.index(previous_batch)
        if previous_batch in batch_ids
        else 0
    )

    batch_id = st.selectbox(
        "Source prediction batch",
        options=batch_ids,
        index=default_index,
        format_func=lambda value: (
            f"#{value} — "
            f"{options[value]['batch_name']} "
            f"({options[value]['successful_records']:,} records)"
        ),
    )

    with st.form("create_campaign_form"):

        campaign_name = st.text_input(
            "Campaign name",
            max_chars=150,
        )

        left, right = st.columns(2)

        with left:

            churn_loss = st.number_input(
                "Estimated loss per churned customer ($)",
                min_value=0.0,
                max_value=1000000.0,
                value=300.0,
                step=25.0,
            )

            contact_cost = st.number_input(
                "Contact cost per customer ($)",
                min_value=0.0,
                max_value=1000000.0,
                value=10.0,
                step=1.0,
            )

        with right:

            success_rate = st.slider(
                "Expected retention success rate (%)",
                min_value=0,
                max_value=100,
                value=30,
            )

            capacity = st.slider(
                "Maximum contact capacity (%)",
                min_value=0,
                max_value=100,
                value=30,
            )

        st.caption(
            "Only customers with positive expected "
            "net benefit are eligible for selection."
        )

        confirmed = st.checkbox(
            "Confirm creation of a draft campaign "
            "and planned database actions."
        )

        submitted = st.form_submit_button(
            "Create campaign",
            type="primary",
        )

    if submitted:

        st.session_state.pop(
            "latest_campaign_result",
            None,
        )

        if not campaign_name.strip():

            st.error("Campaign name is required.")

            return

        if not confirmed:

            st.error(
                "Please confirm the database operation."
            )

            return

        payload = {
            "batch_id": int(batch_id),

            "campaign_name":
                campaign_name.strip(),

            "churn_loss": float(churn_loss),

            "contact_cost": float(contact_cost),

            "success_rate": success_rate / 100,

            "capacity": capacity / 100,
        }

        with st.spinner(
            "Creating retention campaign..."
        ):

            result = api.create_campaign(payload)

        st.session_state[
            "latest_campaign_result"
        ] = result

    saved = st.session_state.get(
        "latest_campaign_result"
    )

    if saved:

        st.caption("Most recently created campaign")

        render_creation_result(saved)


def render_historical_evaluation(result):

    st.subheader("Historical financial simulation")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Actual churners selected",
        result["actual_churners_selected"],
    )

    col2.metric(
        "Expected retained customers",
        f"{result['expected_retained_customers']:.1f}",
    )

    col3.metric(
        "Campaign cost",
        f"${result['campaign_cost']:,.2f}",
    )

    left, right = st.columns(2)

    left.metric(
        "Simulated net savings",
        f"${result['net_savings']:,.2f}",
    )

    roi = result.get("roi_percentage")

    right.metric(
        "Simulated ROI",
        (
            f"{roi:.2f}%"
            if roi is not None
            else "Not available"
        ),
    )

    st.plotly_chart(
        campaign_cost_chart(
            result["no_action_cost"],
            result["total_cost"],
        ),
        width="stretch",
    )

    with st.expander("Complete evaluation results"):

        st.json(result)

    st.warning(
        "These results are historical simulations "
        "based on observed churn labels and assumed "
        "retention effectiveness. They do not represent "
        "actual revenue saved or causal campaign impact."
    )


def render_existing_campaigns(api):

    st.subheader("Existing retention campaigns")

    campaign_page = st.number_input(
        "Campaign list page",
        min_value=1,
        value=1,
        step=1,
    )

    campaigns = api.get_campaigns(
        offset=(int(campaign_page) - 1) * 100,
        limit=100,
    )

    if not campaigns:

        st.info("No campaigns on this page.")

        return

    campaign_options = {
        campaign["id"]: campaign["campaign_name"]
        for campaign in campaigns
    }

    campaign_id = st.selectbox(
        "Select campaign",
        options=list(campaign_options),
        format_func=lambda value: (
            f"#{value} — {campaign_options[value]}"
        ),
    )

    campaign_id = int(campaign_id)

    campaign = api.get_campaign(
        campaign_id
    )

    st.subheader(
        campaign["campaign_name"]
    )

    st.caption(
        f"Status: {campaign['status']}"
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Churn loss",
        f"${float(campaign['churn_loss']):,.2f}",
    )

    col2.metric(
        "Contact cost",
        f"${float(campaign['contact_cost']):,.2f}",
    )

    col3.metric(
        "Success rate",
        f"{float(campaign['success_rate']):.0%}",
    )

    col4.metric(
        "Capacity",
        f"{float(campaign['capacity']):.0%}",
    )

    st.divider()

    st.subheader("Prioritized retention actions")

    page = st.number_input(
        "Action page",
        min_value=1,
        value=1,
        step=1,
        key=f"action_page_{campaign_id}",
    )

    page_size = st.selectbox(
        "Actions per page",
        options=[20, 50, 100],
        index=1,
    )

    actions = api.get_campaign_actions(
        campaign_id=campaign_id,
        offset=(int(page) - 1) * page_size,
        limit=page_size,
    )

    actions_df = pd.DataFrame(actions)

    if actions_df.empty:

        st.info("No actions on this page.")

    else:

        actions_df["expected_net_benefit"] = (
            pd.to_numeric(
                actions_df["expected_net_benefit"]
            )
        )

        display_columns = [
            "priority_rank",
            "prediction_id",
            "action_type",
            "status",
            "expected_net_benefit",
        ]

        st.dataframe(
            actions_df[display_columns],
            hide_index=True,
            width="stretch",
            column_config={
                "expected_net_benefit":
                    st.column_config.NumberColumn(
                        "Expected net benefit",
                        format="$%.2f",
                    ),
            },
        )

        st.download_button(
            "Download displayed actions",
            data=actions_df.to_csv(index=False),
            file_name=(
                f"campaign_{campaign_id}_"
                f"actions_page_{page}.csv"
            ),
            mime="text/csv",
        )

    st.divider()

    batch_id = get_campaign_batch_id(campaign)

    if batch_id is None:

        st.info(
            "The campaign source batch could not "
            "be identified. Historical evaluation "
            "is unavailable."
        )

        return

    st.caption(
        f"Source prediction batch: #{batch_id}"
    )

    if st.button(
        "Evaluate historical campaign",
        type="primary",
    ):

        st.session_state.pop(
            "latest_campaign_evaluation",
            None,
        )

        try:

            with st.spinner(
                "Evaluating historical outcomes..."
            ):

                result = api.evaluate_campaign(
                    campaign_id=campaign_id,
                    batch_id=batch_id,
                )

            st.session_state[
                "latest_campaign_evaluation"
            ] = {
                "campaign_id": campaign_id,
                "batch_id": batch_id,
                "result": result,
            }

        except APIClientError as exc:

            st.warning(
                "Historical evaluation is unavailable. "
                "The source batch may not contain "
                "observed churn outcomes."
            )

            st.caption(str(exc))

    saved = st.session_state.get(
        "latest_campaign_evaluation"
    )

    if (
        saved
        and saved["campaign_id"] == campaign_id
        and saved["batch_id"] == batch_id
    ):

        render_historical_evaluation(
            saved["result"]
        )


def render():

    page_header(
        "Retention Campaigns",
        "Prioritize customers and evaluate "
        "retention strategies using business assumptions.",
    )

    api = RetentionAPIClient()

    mode = st.radio(
        "Campaign workflow",
        options=(
            ["Existing campaigns"]
            if os.getenv("RETENTION_DEMO_MODE") == "1"
            else [
                "Existing campaigns",
                "Create campaign",
            ]
        ),
        horizontal=True,
    )

    try:

        if mode == "Create campaign":

            render_create_campaign(api)

        else:

            render_existing_campaigns(api)

    except APIClientError as exc:

        st.error(str(exc))