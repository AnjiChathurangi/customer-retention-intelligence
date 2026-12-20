"""Validate dashboard API endpoint request contracts."""

from unittest.mock import Mock

import pytest

from dashboard.api_client import RetentionAPIClient

from dashboard.components.customer_form import (
    DEFAULT_CUSTOMER,
)


@pytest.mark.parametrize(
    "method_name,args,kwargs,endpoint,params",
    [
        (
            "get_health",
            (),
            {},
            "/health",
            None,
        ),
        (
            "get_readiness",
            (),
            {},
            "/ready",
            None,
        ),
        (
            "get_model_info",
            (),
            {},
            "/model/info",
            None,
        ),
        (
            "get_customers",
            (),
            {"offset": 20, "limit": 50},
            "/customers",
            {"offset": 20, "limit": 50},
        ),
        (
            "get_customer",
            (15,),
            {},
            "/customers/15",
            None,
        ),
        (
            "get_customer_snapshots",
            (15,),
            {"offset": 10, "limit": 50},
            "/customers/15/snapshots",
            {"offset": 10, "limit": 50},
        ),
        (
            "get_prediction",
            (101,),
            {},
            "/predictions/101",
            None,
        ),
        (
            "get_stored_explanations",
            (101,),
            {},
            "/predictions/101/explanations",
            None,
        ),
        (
            "get_customer_overview",
            (),
            {},
            "/analytics/overview",
            None,
        ),
        (
            "get_batch_overview",
            (6,),
            {},
            "/analytics/batches/6",
            None,
        ),
        (
            "get_high_risk_customers",
            (6,),
            {
                "minimum_probability": 0.7,
                "limit": 50,
            },
            "/analytics/high-risk",
            {
                "batch_id": 6,
                "minimum_probability": 0.7,
                "limit": 50,
            },
        ),
        (
            "get_risk_factors",
            (6,),
            {},
            "/analytics/risk-factors",
            {"batch_id": 6},
        ),
        (
            "get_campaigns",
            (),
            {"offset": 10, "limit": 50},
            "/retention/campaigns",
            {"offset": 10, "limit": 50},
        ),
        (
            "get_campaign",
            (3,),
            {},
            "/retention/campaigns/3",
            None,
        ),
        (
            "get_campaign_actions",
            (3,),
            {"offset": 20, "limit": 100},
            "/retention/campaigns/3/actions",
            {"offset": 20, "limit": 100},
        ),
        (
            "evaluate_campaign",
            (3, 6),
            {},
            "/retention/campaigns/3/evaluation",
            {"batch_id": 6},
        ),
        (
            "get_prediction_batches",
            (),
            {"offset": 10, "limit": 50},
            "/analytics/batches",
            {"offset": 10, "limit": 50},
        ),
    ],
)
def test_get_endpoint_contract(
    monkeypatch,
    method_name,
    args,
    kwargs,
    endpoint,
    params,
):

    client = RetentionAPIClient()

    expected_response = {
        "status": "success",
    }

    request = Mock(
        return_value=expected_response,
    )

    monkeypatch.setattr(
        client,
        "_request",
        request,
    )

    method = getattr(
        client,
        method_name,
    )

    result = method(*args, **kwargs)

    request.assert_called_once_with(
        method="GET",
        endpoint=endpoint,
        params=params,
    )

    assert result == expected_response


@pytest.mark.parametrize(
    "method_name,args,kwargs,endpoint,payload",
    [
        (
            "predict_customer",
            (DEFAULT_CUSTOMER.copy(),),
            {},
            "/predictions/single",
            DEFAULT_CUSTOMER.copy(),
        ),
        (
            "predict_batch",
            ([DEFAULT_CUSTOMER.copy()],),
            {},
            "/predictions/batch",
            {
                "customers": [
                    DEFAULT_CUSTOMER.copy(),
                ],
            },
        ),
        (
            "predict_stored_customer",
            (101,),
            {},
            "/predictions/stored",
            {
                "snapshot_id": 101,
                "include_explanations": True,
            },
        ),
        (
            "predict_stored_customer",
            (101,),
            {"include_explanations": False},
            "/predictions/stored",
            {
                "snapshot_id": 101,
                "include_explanations": False,
            },
        ),
        (
            "explain_customer",
            (DEFAULT_CUSTOMER.copy(),),
            {"top_n": 8},
            "/explanations/single",
            {
                "customer": DEFAULT_CUSTOMER.copy(),
                "top_n": 8,
            },
        ),
        (
            "create_campaign",
            (
                {
                    "batch_id": 6,
                    "campaign_name": "Test campaign",
                    "capacity": 0.3,
                },
            ),
            {},
            "/retention/campaigns",
            {
                "batch_id": 6,
                "campaign_name": "Test campaign",
                "capacity": 0.3,
            },
        ),
    ],
)
def test_post_endpoint_contract(
    monkeypatch,
    method_name,
    args,
    kwargs,
    endpoint,
    payload,
):

    client = RetentionAPIClient()

    expected_response = {
        "status": "success",
    }

    request = Mock(
        return_value=expected_response,
    )

    monkeypatch.setattr(
        client,
        "_request",
        request,
    )

    method = getattr(
        client,
        method_name,
    )

    result = method(*args, **kwargs)

    request.assert_called_once_with(
        method="POST",
        endpoint=endpoint,
        payload=payload,
    )

    assert result == expected_response