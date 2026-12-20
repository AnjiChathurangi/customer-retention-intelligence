"""Customer browsing and profile exploration."""

import pandas as pd
import streamlit as st

from dashboard.api_client import (
    RetentionAPIClient,
    APIClientError,
)

from dashboard.components.layout import page_header


def render_customer_profile(customer):

    st.subheader(
        f"Customer: {customer['customer_id']}"
    )

    snapshot = customer.get("latest_snapshot")

    if snapshot is None:

        for key in (
            "selected_customer_features",
            "selected_snapshot_id",
            "selected_customer_id",
        ):
            st.session_state.pop(key, None)

        st.info("No customer snapshot available.")

        return

    features = snapshot["features"]

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Tenure",
        f"{features['tenure']} months",
    )

    col2.metric(
        "Monthly charges",
        f"${features['MonthlyCharges']:,.2f}",
    )

    total_charges = features["TotalCharges"]

    col3.metric(
        "Total charges",
        (
            f"${total_charges:,.2f}"
            if total_charges is not None
            else "Not available"
        ),
    )

    col4.metric(
        "Contract",
        features["Contract"],
    )

    left, right = st.columns(2)

    with left:

        st.subheader("Customer profile")

        profile_fields = [
            "gender",
            "SeniorCitizen",
            "Partner",
            "Dependents",
            "Contract",
            "PaymentMethod",
            "PaperlessBilling",
        ]

        profile = {
            field: features[field]
            for field in profile_fields
        }

        profile["SeniorCitizen"] = (
            "Yes"
            if features["SeniorCitizen"] == 1
            else "No"
        )

        st.dataframe(
            pd.DataFrame(
                profile.items(),
                columns=["Attribute", "Value"],
            ),
            hide_index=True,
            width="stretch",
        )

    with right:

        st.subheader("Subscribed services")

        service_fields = [
            "PhoneService",
            "MultipleLines",
            "InternetService",
            "OnlineSecurity",
            "OnlineBackup",
            "DeviceProtection",
            "TechSupport",
            "StreamingTV",
            "StreamingMovies",
        ]

        st.dataframe(
            pd.DataFrame(
                [
                    (field, features[field])
                    for field in service_fields
                ],
                columns=["Service", "Status"],
            ),
            hide_index=True,
            width="stretch",
        )

    st.caption(
        f"Snapshot ID: {snapshot['id']} | "
        f"Source: {snapshot['data_source']}"
    )

    st.session_state["selected_customer_features"] = (
        features.copy()
    )

    st.session_state["selected_snapshot_id"] = (
        snapshot["id"]
    )

    st.session_state["selected_customer_id"] = (
        customer["customer_id"]
    )


def render():

    page_header(
        "Customer Explorer",
        "Browse customer records, inspect profiles "
        "and explore historical snapshots.",
    )

    api = RetentionAPIClient()

    try:

        left, right = st.columns(2)

        with left:

            page_size = st.selectbox(
                "Customers per page",
                options=[10, 20, 50, 100],
                index=1,
            )

        initial = api.get_customers(
            offset=0,
            limit=1,
        )

        total = initial["total"]

        if total == 0:

            st.info("No customers available.")

            return

        total_pages = max(
            1,
            (total + page_size - 1) // page_size,
        )

        with right:

            page = st.number_input(
                "Page",
                min_value=1,
                max_value=total_pages,
                value=1,
                step=1,
                key=f"customer_page_{page_size}",
            )

        offset = (int(page) - 1) * page_size

        result = api.get_customers(
            offset=offset,
            limit=page_size,
        )

        customers = pd.DataFrame(
            result["customers"]
        )

        st.caption(
            f"Page {page} of {total_pages} | "
            f"{total:,} total customers"
        )

        if customers.empty:

            st.info("No records on this page.")

            return

        search = st.text_input(
            "Filter customers on this page",
            placeholder="Enter customer ID",
        )

        if search:

            customers = customers[
                customers["customer_id"]
                .astype(str)
                .str.contains(
                    search,
                    case=False,
                    regex=False,
                    na=False,
                )
            ]

        st.dataframe(
            customers,
            hide_index=True,
            width="stretch",
        )

        if customers.empty:

            st.info("No matching customers on this page.")

            return

        customer_options = dict(
            zip(
                customers["id"],
                customers["customer_id"],
            )
        )

        selected_id = st.selectbox(
            "Select customer",
            options=list(customer_options),
            format_func=lambda value: (
                customer_options[value]
            ),
        )

        st.divider()

        customer = api.get_customer(
            int(selected_id)
        )

        render_customer_profile(customer)

        with st.expander("Customer snapshot history"):

            history = api.get_customer_snapshots(
                int(selected_id),
                limit=100,
            )

            if history:

                history_df = pd.json_normalize(
                    history
                )

                st.dataframe(
                    history_df,
                    hide_index=True,
                    width="stretch",
                )

            else:

                st.info("No snapshot history available.")

        st.info(
            "This customer is now selected for "
            "prediction and explainability workflows."
        )

    except APIClientError as exc:

        st.error(str(exc))