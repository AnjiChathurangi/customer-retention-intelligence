"""Automated tests for customer exploration."""

import pytest

from streamlit.testing.v1 import AppTest

from dashboard.api_client import (
    RetentionAPIClient,
    APIClientError,
)

from dashboard.components.customer_form import (
    DEFAULT_CUSTOMER,
)


@pytest.fixture
def customer_response():

    return {
        "id": 1,
        "customer_id": "TEST-CUSTOMER-001",
        "latest_snapshot": {
            "id": 101,
            "data_source": "synthetic_test",
            "features": DEFAULT_CUSTOMER.copy(),
        },
    }


@pytest.fixture
def customer_backend(
    monkeypatch,
    customer_response,
):

    customers = [
        {
            "id": 1,
            "customer_id": "TEST-CUSTOMER-001",
        },
        {
            "id": 2,
            "customer_id": "TEST-CUSTOMER-002",
        },
    ]

    calls = []

    def get_customers(self, offset=0, limit=20):

        calls.append((offset, limit))

        return {
            "total": len(customers),
            "offset": offset,
            "limit": limit,
            "customers": customers[
                offset:offset + limit
            ],
        }

    def get_customer(self, customer_id):

        return {
            **customer_response,
            "id": customer_id,
            "customer_id": (
                f"TEST-CUSTOMER-{customer_id:03d}"
            ),
        }

    monkeypatch.setattr(
        RetentionAPIClient,
        "get_customers",
        get_customers,
    )

    monkeypatch.setattr(
        RetentionAPIClient,
        "get_customer",
        get_customer,
    )

    monkeypatch.setattr(
        RetentionAPIClient,
        "get_customer_snapshots",
        lambda self, *args, **kwargs: [
            customer_response["latest_snapshot"]
        ],
    )

    return {
        "customers": customers,
        "calls": calls,
    }


def create_app():

    return AppTest.from_string(
        """
from dashboard.views.customers import render

render()
""",
        default_timeout=30,
    )


def get_metrics(app):

    return {
        metric.label: metric.value
        for metric in app.metric
    }


def test_customer_profile(
    customer_backend,
    customer_response,
):

    app = create_app().run()

    assert not app.exception

    metrics = get_metrics(app)

    assert metrics["Tenure"] == "12 months"

    assert metrics["Monthly charges"] == "$85.50"

    assert metrics["Total charges"] == "$1,026.00"

    assert metrics["Contract"] == "Month-to-month"

    assert app.session_state[
        "selected_customer_id"
    ] == "TEST-CUSTOMER-001"

    assert app.session_state[
        "selected_snapshot_id"
    ] == 101

    assert app.session_state[
        "selected_customer_features"
    ] == DEFAULT_CUSTOMER

    assert len(app.dataframe) >= 4


def test_customer_selection(customer_backend):

    app = create_app().run()

    selector = next(
        item
        for item in app.selectbox
        if item.label == "Select customer"
    )

    selector.set_value(2).run()

    assert not app.exception

    assert app.session_state[
        "selected_customer_id"
    ] == "TEST-CUSTOMER-002"


def test_customer_search(customer_backend):

    app = create_app().run()

    search = next(
        item
        for item in app.text_input
        if item.label == (
            "Filter customers on this page"
        )
    )

    search.set_value("customer-002").run()

    assert not app.exception

    assert app.session_state[
        "selected_customer_id"
    ] == "TEST-CUSTOMER-002"

    assert len(app.dataframe[0].value) == 1


def test_customer_search_without_matches(
    customer_backend,
):

    app = create_app().run()

    app.text_input[0].set_value(
        "NONEXISTENT"
    ).run()

    assert not app.exception

    assert any(
        "No matching customers" in item.value
        for item in app.info
    )


def test_customer_pagination(customer_backend):

    customer_backend["customers"].extend([
        {
            "id": index,
            "customer_id": (
                f"TEST-CUSTOMER-{index:03d}"
            ),
        }
        for index in range(3, 26)
    ])

    app = create_app().run()

    app.number_input[0].set_value(2).run()

    assert not app.exception

    assert (20, 20) in customer_backend["calls"]

    assert len(app.dataframe[0].value) == 5


def test_empty_customer_database(monkeypatch):

    monkeypatch.setattr(
        RetentionAPIClient,
        "get_customers",
        lambda self, **kwargs: {
            "total": 0,
            "customers": [],
        },
    )

    app = create_app().run()

    assert not app.exception

    assert any(
        "No customers available" in item.value
        for item in app.info
    )


def test_empty_customer_page(monkeypatch):

    monkeypatch.setattr(
        RetentionAPIClient,
        "get_customers",
        lambda self, **kwargs: {
            "total": 10,
            "customers": [],
        },
    )

    app = create_app().run()

    assert not app.exception

    assert any(
        "No records on this page" in item.value
        for item in app.info
    )


def test_customer_without_snapshot(
    monkeypatch,
    customer_backend,
    customer_response,
):

    app = create_app().run()

    assert not app.exception

    customer_response["latest_snapshot"] = None

    monkeypatch.setattr(
        RetentionAPIClient,
        "get_customer_snapshots",
        lambda self, *args, **kwargs: [],
    )

    app.run()

    assert not app.exception

    assert any(
        "No customer snapshot available" in item.value
        for item in app.info
    )

    for key in (
        "selected_customer_features",
        "selected_snapshot_id",
        "selected_customer_id",
    ):

        assert key not in app.session_state


def test_customer_without_total_charges(
    customer_backend,
    customer_response,
):

    features = customer_response[
        "latest_snapshot"
    ]["features"]

    features.update({
        "tenure": 0,
        "TotalCharges": None,
        "SeniorCitizen": 1,
    })

    app = create_app().run()

    assert not app.exception

    assert get_metrics(app)[
        "Total charges"
    ] == "Not available"

    assert get_metrics(app)[
        "Tenure"
    ] == "0 months"

    profile = app.dataframe[1].value

    senior_status = profile.loc[
        profile["Attribute"] == "SeniorCitizen",
        "Value",
    ].iloc[0]

    assert senior_status == "Yes"


def test_empty_snapshot_history(
    monkeypatch,
    customer_backend,
):

    monkeypatch.setattr(
        RetentionAPIClient,
        "get_customer_snapshots",
        lambda self, *args, **kwargs: [],
    )

    app = create_app().run()

    assert not app.exception

    assert any(
        "No snapshot history available" in item.value
        for item in app.info
    )


def test_customer_backend_failure(monkeypatch):

    def failing_request(self, **kwargs):

        raise APIClientError("Customers unavailable.")

    monkeypatch.setattr(
        RetentionAPIClient,
        "get_customers",
        failing_request,
    )

    app = create_app().run()

    assert not app.exception

    assert any(
        "Customers unavailable" in item.value
        for item in app.error
    )