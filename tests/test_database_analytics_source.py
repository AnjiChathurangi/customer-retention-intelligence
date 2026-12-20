from unittest.mock import Mock

import pytest

from src.database.analytics import get_customer_overview


@pytest.mark.parametrize(
    "source",
    [
        None,
        "synthetic_portfolio_demo_v1",
    ],
)
def test_customer_overview_data_source(
    monkeypatch,
    source,
):

    if source is None:

        monkeypatch.delenv(
            "RETENTION_DATA_SOURCE",
            raising=False,
        )

        expected = "telco_customer_churn_v1"

    else:

        monkeypatch.setenv(
            "RETENTION_DATA_SOURCE",
            source,
        )

        expected = source

    session = Mock()

    session.execute.return_value \
        .mappings.return_value \
        .one.return_value = {
            "total_customers": 300,
        }

    result = get_customer_overview(session)

    assert result["total_customers"] == 300

    assert result["data_source"] == expected

    query, parameters = session.execute.call_args.args

    assert ":data_source" in str(query)

    assert parameters == {
        "data_source": expected,
    }