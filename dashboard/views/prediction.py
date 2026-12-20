"""Interactive customer churn prediction workflows."""

import io

import os

import numpy as np
import pandas as pd
import streamlit as st

from dashboard.api_client import (
    RetentionAPIClient,
    APIClientError,
)

from dashboard.components.layout import page_header

from dashboard.components.customer_form import (
    DEFAULT_CUSTOMER,
    RAW_FEATURES,
    customer_feature_inputs,
    validate_customer_features,
)

from dashboard.components.charts import (
    probability_gauge,
    churn_distribution_chart,
)


def render_prediction_result(result):

    probability = result["churn_probability"]

    threshold = result["classification_threshold"]

    st.divider()

    st.subheader("Prediction result")

    left, right = st.columns([3, 2])

    with left:

        st.plotly_chart(
            probability_gauge(
                probability,
                threshold,
            ),
            width="stretch",
        )

    with right:

        st.metric(
            "Churn probability",
            f"{probability:.2%}",
        )

        st.metric(
            "Classification threshold",
            f"{threshold:.0%}",
        )

        st.metric(
            "Model version",
            result["model_version"],
        )

        if result["predicted_churn"] == 1:

            st.error("Predicted class: Churn")

        else:

            st.success("Predicted class: No Churn")

    st.caption(
        "The probability is a model estimate, "
        "not a guaranteed customer outcome."
    )


def run_single_prediction(api, customer):

    errors = validate_customer_features(customer)

    if errors:

        for error in errors:

            st.error(error)

        return

    try:

        with st.spinner("Generating prediction..."):

            result = api.predict_customer(customer)

        st.session_state["latest_prediction"] = {
            "features": customer.copy(),
            "result": result,
        }

    except APIClientError as exc:

        st.error(str(exc))


def render_manual_prediction(api):

    st.caption(
        "Enter a customer profile to estimate churn risk."
    )

    with st.form("manual_prediction_form"):

        customer = customer_feature_inputs(
            key_prefix="manual_prediction",
        )

        submitted = st.form_submit_button(
            "Predict churn",
            type="primary",
        )

    if submitted:

        st.session_state.pop(
            "latest_prediction",
            None,
        )

        run_single_prediction(
            api,
            customer,
        )

    saved = st.session_state.get(
        "latest_prediction"
    )

    if saved:

        st.caption(
            "Result from the most recently "
            "submitted customer profile."
        )

        render_prediction_result(
            saved["result"]
        )


def render_existing_customer(api):

    features = st.session_state.get(
        "selected_customer_features"
    )

    snapshot_id = st.session_state.get(
        "selected_snapshot_id"
    )

    customer_id = st.session_state.get(
        "selected_customer_id"
    )

    if features is None or snapshot_id is None:

        st.info(
            "Select a customer in Customer Explorer first."
        )

        return

    st.subheader(
        f"Selected customer: {customer_id}"
    )

    st.caption(
        f"Snapshot ID: {snapshot_id}"
    )

    st.dataframe(
        pd.DataFrame(
            features.items(),
            columns=["Feature", "Value"],
        ).astype(str),
        hide_index=True,
        width="stretch",
    )

    left, right = st.columns(2)

    with left:

        if st.button(
            "Predict selected customer",
            type="primary",
        ):

            st.session_state.pop(
                "latest_prediction",
                None,
            )

            run_single_prediction(
                api,
                features,
            )

    with right:

        include_explanations = st.checkbox(
            "Store SHAP explanations",
            value=True,
        )

        confirm_storage = st.checkbox(
            "Confirm database write",
        )

        if st.button(
            "Predict and save to database",
            disabled=(
                not confirm_storage
                or os.getenv("RETENTION_DEMO_MODE") == "1"
            ),
        ):

            try:

                with st.spinner(
                    "Saving customer prediction..."
                ):

                    stored = api.predict_stored_customer(
                        snapshot_id=snapshot_id,
                        include_explanations=include_explanations,
                    )

                    result = api.get_prediction(
                        stored["prediction_id"]
                    )

                st.session_state["latest_prediction"] = {
                    "features": features.copy(),
                    "result": result,
                }

                st.session_state[
                    "latest_stored_prediction"
                ] = {
                    **stored,
                    "snapshot_id": snapshot_id,
                }

                st.success(
                    "Prediction saved successfully."
                )

            except APIClientError as exc:

                st.error(str(exc))

    saved = st.session_state.get(
        "latest_prediction"
    )

    if saved and saved["features"] == features:

        render_prediction_result(
            saved["result"]
        )

    stored = st.session_state.get(
        "latest_stored_prediction"
    )

    if stored and stored["snapshot_id"] == snapshot_id:

        with st.expander("Stored prediction information"):

            st.json(stored)


def prepare_batch_records(dataframe):

    if dataframe.columns.duplicated().any():

        raise ValueError(
            "Duplicate feature columns are not allowed."
        )

    missing = set(RAW_FEATURES) - set(dataframe.columns)

    unexpected = set(dataframe.columns) - set(RAW_FEATURES)

    if missing:

        raise ValueError(
            f"Missing features: {sorted(missing)}"
        )

    if unexpected:

        raise ValueError(
            f"Unexpected columns: {sorted(unexpected)}"
        )

    if dataframe.empty:

        raise ValueError("The CSV file is empty.")

    if len(dataframe) > 1000:

        raise ValueError(
            "Maximum batch size is 1,000 customers."
        )

    dataframe = dataframe.loc[
        :,
        list(RAW_FEATURES),
    ].copy()

    numeric_fields = [
        "SeniorCitizen",
        "tenure",
        "MonthlyCharges",
        "TotalCharges",
    ]

    for column in numeric_fields:

        dataframe[column] = pd.to_numeric(
            dataframe[column],
            errors="raise",
        )

    required_numeric = [
        "SeniorCitizen",
        "tenure",
        "MonthlyCharges",
    ]

    if dataframe[required_numeric].isna().any().any():

        raise ValueError(
            "Required numeric features contain missing values."
        )

    numeric_values = dataframe[
        numeric_fields
    ].to_numpy(dtype=float)

    if np.isinf(numeric_values).any():

        raise ValueError(
            "Infinite numeric values are not allowed."
        )

    if not dataframe["SeniorCitizen"].isin([0, 1]).all():

        raise ValueError(
            "SeniorCitizen must contain only 0 or 1."
        )

    if (dataframe["tenure"] > 2147483647).any():

        raise ValueError(
            "Tenure exceeds the supported integer range."
        )

    if (dataframe["tenure"] % 1 != 0).any():

        raise ValueError(
            "Tenure must contain whole numbers."
        )

    if (dataframe[numeric_fields] < 0).any().any():

        raise ValueError(
            "Negative numeric values are not allowed."
        )

    invalid_total = (
        dataframe["TotalCharges"].isna()
        & (dataframe["tenure"] != 0)
    )

    if invalid_total.any():

        raise ValueError(
            "Missing TotalCharges requires zero tenure."
        )

    dataframe["SeniorCitizen"] = dataframe[
        "SeniorCitizen"
    ].astype(int)

    dataframe["tenure"] = dataframe[
        "tenure"
    ].astype(int)

    categorical_fields = [
        column
        for column in RAW_FEATURES
        if column not in numeric_fields
    ]

    for column in categorical_fields:

        if dataframe[column].isna().any():

            raise ValueError(
                f"Missing values in {column}."
            )

        dataframe[column] = dataframe[
            column
        ].astype(str).str.strip()

        if dataframe[column].eq("").any():

            raise ValueError(
                f"Empty category in {column}."
            )

    records = (
        dataframe.astype(object)
        .where(pd.notna(dataframe), None)
        .to_dict(orient="records")
    )

    for index, record in enumerate(records, start=1):

        errors = validate_customer_features(record)

        if errors:

            raise ValueError(
                f"CSV record {index}: {errors[0]}"
            )

    return records


def render_batch_prediction(api):

    st.subheader("CSV batch prediction")

    st.caption(
        "Upload up to 1,000 customers containing "
        "the 19 required model features."
    )

    template = pd.DataFrame(
        [DEFAULT_CUSTOMER]
    ).to_csv(index=False)

    st.download_button(
        "Download CSV template",
        data=template,
        file_name="customer_prediction_template.csv",
        mime="text/csv",
    )

    uploaded_file = st.file_uploader(
        "Upload customer CSV",
        type=["csv"],
    )

    if uploaded_file is None:

        return

    try:

        file_bytes = uploaded_file.getvalue()

        dataframe = pd.read_csv(
            io.BytesIO(file_bytes)
        )

        records = prepare_batch_records(dataframe)

    except (
        ValueError,
        UnicodeDecodeError,
        pd.errors.ParserError,
    ) as exc:

        st.error(str(exc))

        return

    st.success(
        f"{len(records):,} customer records validated."
    )

    st.dataframe(
        dataframe.head(10),
        hide_index=True,
        width="stretch",
    )

    if st.button(
        "Generate batch predictions",
        type="primary",
    ):

        st.session_state.pop(
            "latest_batch_prediction",
            None,
        )

        try:

            with st.spinner(
                "Generating batch predictions..."
            ):

                result = api.predict_batch(records)

            st.session_state[
                "latest_batch_prediction"
            ] = {
                "file_bytes": file_bytes,
                "result": result,
            }

        except APIClientError as exc:

            st.error(str(exc))

    saved = st.session_state.get(
        "latest_batch_prediction"
    )

    if not saved or saved["file_bytes"] != file_bytes:

        return

    result = saved["result"]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total customers",
        result["total_customers"],
    )

    col2.metric(
        "Predicted churners",
        result["predicted_churners"],
    )

    col3.metric(
        "Predicted non-churners",
        result["predicted_non_churners"],
    )

    st.plotly_chart(
        churn_distribution_chart(
            result["predicted_churners"],
            result["predicted_non_churners"],
            title="Batch prediction distribution",
        ),
        width="stretch",
    )

    predictions = pd.DataFrame(
        result["predictions"]
    )

    output = pd.concat(
        [
            dataframe.reset_index(drop=True),
            predictions.reset_index(drop=True),
        ],
        axis=1,
    )

    st.dataframe(
        output,
        hide_index=True,
        width="stretch",
    )

    st.download_button(
        "Download prediction results",
        data=output.to_csv(index=False),
        file_name="customer_churn_predictions.csv",
        mime="text/csv",
    )

    st.caption(
        "CSV predictions are not automatically "
        "saved to the database."
    )


def render():

    page_header(
        "Churn Prediction",
        "Generate individual and batch customer "
        "churn predictions.",
    )

    api = RetentionAPIClient()

    mode = st.radio(
        "Prediction mode",
        options=[
            "Manual input",
            "Existing customer",
            "CSV batch prediction",
        ],
        horizontal=True,
    )

    if mode == "Manual input":

        render_manual_prediction(api)

    elif mode == "Existing customer":

        render_existing_customer(api)

    else:

        render_batch_prediction(api)