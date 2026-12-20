"""Reusable customer feature input components."""

import streamlit as st


DEFAULT_CUSTOMER = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 12,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 85.5,
    "TotalCharges": 1026.0,
}


RAW_FEATURES = tuple(DEFAULT_CUSTOMER)


def category_input(
    label,
    feature,
    options,
    defaults,
    key_prefix,
):

    options = list(options)

    current = defaults[feature]

    if current not in options:

        options.append(current)

    return st.selectbox(
        label,
        options=options,
        index=options.index(current),
        key=f"{key_prefix}_{feature}",
    )


def customer_feature_inputs(
    key_prefix,
    defaults=None,
):

    defaults = {
        **DEFAULT_CUSTOMER,
        **(defaults or {}),
    }

    customer = {}

    def select(label, feature, options):

        customer[feature] = category_input(
            label,
            feature,
            options,
            defaults,
            key_prefix,
        )

    st.subheader("Customer profile")

    col1, col2, col3 = st.columns(3)

    with col1:

        select(
            "Gender",
            "gender",
            ["Female", "Male"],
        )

        select(
            "Partner",
            "Partner",
            ["Yes", "No"],
        )

    with col2:

        customer["SeniorCitizen"] = st.selectbox(
            "Senior citizen",
            options=[0, 1],
            index=int(defaults["SeniorCitizen"]),
            format_func=lambda value: (
                "Yes" if value == 1 else "No"
            ),
            key=f"{key_prefix}_senior",
        )

        select(
            "Dependents",
            "Dependents",
            ["Yes", "No"],
        )

    with col3:

        customer["tenure"] = int(
            st.number_input(
                "Tenure (months)",
                min_value=0,
                value=int(defaults["tenure"]),
                step=1,
                key=f"{key_prefix}_tenure",
            )
        )

    st.subheader("Subscribed services")

    col1, col2, col3 = st.columns(3)

    with col1:

        select(
            "Phone service",
            "PhoneService",
            ["Yes", "No"],
        )

        select(
            "Multiple lines",
            "MultipleLines",
            ["Yes", "No", "No phone service"],
        )

        select(
            "Internet service",
            "InternetService",
            ["DSL", "Fiber optic", "No"],
        )

    service_options = [
        "Yes",
        "No",
        "No internet service",
    ]

    with col2:

        select(
            "Online security",
            "OnlineSecurity",
            service_options,
        )

        select(
            "Online backup",
            "OnlineBackup",
            service_options,
        )

        select(
            "Device protection",
            "DeviceProtection",
            service_options,
        )

    with col3:

        select(
            "Technical support",
            "TechSupport",
            service_options,
        )

        select(
            "Streaming TV",
            "StreamingTV",
            service_options,
        )

        select(
            "Streaming movies",
            "StreamingMovies",
            service_options,
        )

    st.subheader("Contract and billing")

    col1, col2, col3 = st.columns(3)

    with col1:

        select(
            "Contract type",
            "Contract",
            [
                "Month-to-month",
                "One year",
                "Two year",
            ],
        )

        select(
            "Paperless billing",
            "PaperlessBilling",
            ["Yes", "No"],
        )

    with col2:

        select(
            "Payment method",
            "PaymentMethod",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
        )

    with col3:

        customer["MonthlyCharges"] = float(
            st.number_input(
                "Monthly charges ($)",
                min_value=0.0,
                value=float(defaults["MonthlyCharges"]),
                step=1.0,
                key=f"{key_prefix}_monthly",
            )
        )

        total_charges = st.number_input(
            "Total charges ($)",
            min_value=0.0,
            value=float(
                defaults["TotalCharges"] or 0
            ),
            step=10.0,
            key=f"{key_prefix}_total",
        )

        missing_total = st.checkbox(
            "Total charges unavailable",
            value=defaults["TotalCharges"] is None,
            key=f"{key_prefix}_missing_total",
        )

        customer["TotalCharges"] = (
            None
            if missing_total
            else float(total_charges)
        )

    return {
        feature: customer[feature]
        for feature in RAW_FEATURES
    }


def validate_customer_features(customer):

    errors = []

    if (
        customer["TotalCharges"] is None
        and customer["tenure"] != 0
    ):

        errors.append(
            "Total charges can be unavailable only "
            "when tenure is zero."
        )

    if customer["PhoneService"] == "No":

        if customer["MultipleLines"] != "No phone service":

            errors.append(
                "Customers without phone service must "
                "select 'No phone service' for multiple lines."
            )

    elif customer["MultipleLines"] == "No phone service":

        errors.append(
            "Multiple lines must be Yes or No "
            "when phone service is available."
        )

    internet_features = [
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
    ]

    for feature in internet_features:

        if customer["InternetService"] == "No":

            if customer[feature] != "No internet service":

                errors.append(
                    f"{feature} must be 'No internet service'."
                )

        elif customer[feature] == "No internet service":

            errors.append(
                f"{feature} must be Yes or No "
                "when internet service is available."
            )

    return errors