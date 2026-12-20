import pandas as pd

import os

from sqlalchemy import text


def get_customer_overview(session):

    """Retrieve customer population statistics."""

    data_source = os.getenv(
        "RETENTION_DATA_SOURCE",
        "telco_customer_churn_v1",
    )

    query = text("""
        SELECT
            COUNT(*) AS total_customers,

            COUNT(*) FILTER (
                WHERE observed_churn IS TRUE
            ) AS observed_churners,

            COUNT(*) FILTER (
                WHERE observed_churn IS FALSE
            ) AS observed_non_churners,

            AVG(monthly_charges)
                AS average_monthly_charges,

            AVG(tenure)
                AS average_tenure

        FROM retention.customer_snapshots

        WHERE data_source = :data_source
    """)

    result = dict(
        session.execute(
            query,
            {"data_source": data_source},
        ).mappings().one()
    )

    result["data_source"] = data_source

    return result


def get_batch_overview(session, batch_id):

    """Retrieve prediction statistics for a batch."""

    query = text("""
        SELECT
            COUNT(*) AS total_predictions,

            COUNT(*) FILTER (
                WHERE predicted_churn = 1
            ) AS predicted_churners,

            COUNT(*) FILTER (
                WHERE predicted_churn = 0
            ) AS predicted_non_churners,

            AVG(churn_probability)
                AS average_churn_probability,

            MIN(churn_probability)
                AS minimum_probability,

            MAX(churn_probability)
                AS maximum_probability

        FROM retention.churn_predictions

        WHERE batch_id = :batch_id
    """)

    return dict(

        session.execute(
            query,
            {"batch_id": batch_id},
        ).mappings().one()
    )


def get_high_risk_customers(
    session,
    batch_id,
    minimum_probability=0.35,
    limit=100,
):

    """Retrieve customers ranked by churn probability."""

    if not 0 <= minimum_probability <= 1:

        raise ValueError(
            "Invalid minimum probability."
        )

    if not isinstance(limit, int) or not 1 <= limit <= 1000:

        raise ValueError("Invalid limit.")

    query = text("""
        SELECT
            c.customer_id,

            p.id AS prediction_id,

            s.tenure,

            s.contract,

            s.internet_service,

            s.monthly_charges,

            p.churn_probability,

            p.predicted_churn,

            p.model_version

        FROM retention.churn_predictions p

        JOIN retention.customer_snapshots s
            ON p.snapshot_id = s.id

        JOIN retention.customers c
            ON s.customer_id = c.id

        WHERE p.batch_id = :batch_id

        AND p.churn_probability >= :minimum_probability

        ORDER BY
            p.churn_probability DESC,
            p.id

        LIMIT :limit
    """)

    return pd.read_sql(

        query,

        session.connection(),

        params={

            "batch_id": batch_id,

            "minimum_probability":
                minimum_probability,

            "limit": limit,
        },
    )


def get_batch_risk_factors(session, batch_id):

    """Aggregate explanation contributions for a batch."""

    query = text("""
        SELECT
            e.feature_name,

            e.display_name,

            p.explanation_method,

            p.explanation_version,

            AVG(ABS(e.contribution))
                AS mean_absolute_contribution,

            AVG(e.contribution)
                AS mean_contribution,

            COUNT(*) FILTER (
                WHERE e.contribution > 0
            ) AS risk_increasing_count

        FROM retention.prediction_explanations e

        JOIN retention.churn_predictions p
            ON e.prediction_id = p.id

        WHERE p.batch_id = :batch_id

        GROUP BY
            e.feature_name,
            e.display_name,
            p.explanation_method,
            p.explanation_version

        ORDER BY mean_absolute_contribution DESC
    """)

    return pd.read_sql(

        query,

        session.connection(),

        params={"batch_id": batch_id},
    )