from decimal import Decimal, ROUND_HALF_UP

import numpy as np
import pandas as pd

from sqlalchemy import text

from src.database.connection import session_scope

from src.database.repositories.retention_repository import (
    RetentionRepository,
)

from src.decision_optimization import (
    prioritize_customers,
    evaluate_business_outcome,
)

from src.model_config import (
    CHURN_LOSS,
    RETENTION_CONTACT_COST,
    RETENTION_SUCCESS_RATE,
    RETENTION_CAPACITY,
)


def money(value):

    return Decimal(str(value)).quantize(
        Decimal("0.01"),
        rounding=ROUND_HALF_UP,
    )


class RetentionService:

    """Customer prioritization and campaign management."""

    def __init__(self, session_factory):

        self.session_factory = session_factory


    def create_campaign_from_batch(

        self,

        batch_id,

        campaign_name,

        churn_loss=CHURN_LOSS,

        contact_cost=RETENTION_CONTACT_COST,

        success_rate=RETENTION_SUCCESS_RATE,

        capacity=RETENTION_CAPACITY,
    ):

        if not isinstance(campaign_name, str):

            raise ValueError("Invalid campaign name.")

        campaign_name = campaign_name.strip()

        if not campaign_name or len(campaign_name) > 150:

            raise ValueError("Invalid campaign name.")

        if not np.isfinite(
            [churn_loss, contact_cost, success_rate, capacity]
        ).all():

            raise ValueError("Invalid campaign assumptions.")

        if churn_loss < 0 or contact_cost < 0:

            raise ValueError("Costs cannot be negative.")

        if not 0 <= success_rate <= 1:

            raise ValueError("Invalid success rate.")

        if not 0 <= capacity <= 1:

            raise ValueError("Invalid campaign capacity.")

        # Match database precision before making decisions.

        churn_loss = float(money(churn_loss))

        contact_cost = float(money(contact_cost))

        success_rate = round(float(success_rate), 6)

        capacity = round(float(capacity), 6)

        with session_scope(self.session_factory) as session:

            repository = RetentionRepository(session)

            batch = session.execute(

                text("""
                    SELECT
                        status,
                        total_records,
                        successful_records

                    FROM retention.prediction_batches

                    WHERE id = :batch_id
                """),

                {"batch_id": batch_id},

            ).mappings().one_or_none()

            if batch is None:

                raise ValueError("Unknown prediction batch.")

            if batch["status"] != "completed":

                raise ValueError(
                    "Prediction batch is not completed."
                )

            candidates = pd.read_sql(

                text("""
                    SELECT
                        p.id AS prediction_id,

                        s.customer_id,

                        p.churn_probability

                    FROM retention.churn_predictions p

                    JOIN retention.customer_snapshots s
                        ON p.snapshot_id = s.id

                    WHERE p.batch_id = :batch_id

                    ORDER BY s.id, p.id
                """),

                session.connection(),

                params={"batch_id": batch_id},
            )

            if candidates.empty:

                raise ValueError("No candidate predictions.")

            if not (

                len(candidates)
                == batch["total_records"]
                == batch["successful_records"]
            ):

                raise ValueError(
                    "Prediction batch counts do not reconcile."
                )

            if candidates["customer_id"].duplicated().any():

                raise ValueError(
                    "Batch contains duplicate customers."
                )

            decisions = prioritize_customers(

                y_probability=(
                    candidates["churn_probability"]
                    .to_numpy()
                ),

                capacity=capacity,

                churn_loss=churn_loss,

                contact_cost=contact_cost,

                success_rate=success_rate,
            )

            candidates = candidates.assign(

                expected_net_benefit=(
                    decisions["expected_net_benefit"]
                    .to_numpy()
                ),

                selected_for_retention=(
                    decisions["selected_for_retention"]
                    .to_numpy()
                ),
            )

            selected = (

                candidates.loc[

                    candidates["selected_for_retention"]
                    == 1
                ]

                .sort_values(

                    "expected_net_benefit",

                    ascending=False,

                    kind="stable",
                )

                .reset_index(drop=True)
            )

            campaign = repository.create_campaign(

                campaign_name=campaign_name,

                description=(
                    f"Retention plan generated from "
                    f"prediction batch {batch_id}."
                ),

                status="draft",

                churn_loss=money(churn_loss),

                contact_cost=money(contact_cost),

                success_rate=Decimal(str(success_rate)),

                capacity=Decimal(str(capacity)),
            )

            records = []

            for rank, row in enumerate(

                selected.itertuples(index=False),

                start=1,
            ):

                records.append({

                    "campaign_id": campaign.id,

                    "prediction_id":
                        int(row.prediction_id),

                    "action_type":
                        "customer_contact",

                    "status":
                        "planned",

                    "priority_rank":
                        rank,

                    "expected_net_benefit":
                        money(row.expected_net_benefit),
                })

            inserted = repository.bulk_create_actions(
                records
            )

            session.flush()

            summary = {

                "campaign_id": campaign.id,

                "campaign_name": campaign_name,

                "status": campaign.status,

                "batch_id": batch_id,

                "evaluated_customers":
                    len(candidates),

                "selected_customers":
                    inserted,

                "maximum_contacts":
                    int(np.floor(len(candidates) * capacity)),

                "estimated_contact_cost":
                    float(inserted * contact_cost),

                "expected_net_benefit":
                    float(
                        sum(
                            record["expected_net_benefit"]
                            for record in records
                        )
                    ),
            }

        return summary


    def evaluate_historical_campaign(
        self,
        campaign_id,
        batch_id,
    ):

        """Retrospective simulation using observed labels."""

        with session_scope(self.session_factory) as session:

            repository = RetentionRepository(session)

            campaign = repository.get_campaign(
                campaign_id
            )

            if campaign is None:

                raise ValueError("Unknown campaign.")

            query = text("""
                SELECT
                    p.id AS prediction_id,

                    s.observed_churn::integer AS actual,

                    CASE
                        WHEN a.id IS NOT NULL THEN 1
                        ELSE 0
                    END AS selected

                FROM retention.churn_predictions p

                JOIN retention.customer_snapshots s
                    ON p.snapshot_id = s.id

                LEFT JOIN retention.retention_actions a

                    ON a.prediction_id = p.id

                    AND a.campaign_id = :campaign_id

                WHERE p.batch_id = :batch_id
            """)

            evaluation = pd.read_sql(

                query,

                session.connection(),

                params={

                    "campaign_id": campaign_id,

                    "batch_id": batch_id,
                },
            )

            action_count = len(
                repository.get_campaign_actions(campaign_id)
            )

            if evaluation.empty:

                raise ValueError("No evaluation records.")

            if evaluation["actual"].isna().any():

                raise ValueError(
                    "Observed churn labels are unavailable."
                )

            if evaluation["selected"].sum() != action_count:

                raise ValueError(
                    "Campaign actions do not match batch."
                )

            actual = evaluation["actual"]

            selected = evaluation["selected"]

            tp = int(((actual == 1) & (selected == 1)).sum())

            fp = int(((actual == 0) & (selected == 1)).sum())

            fn = int(((actual == 1) & (selected == 0)).sum())

            tn = int(((actual == 0) & (selected == 0)).sum())

            metrics = evaluate_business_outcome(

                true_positives=tp,

                false_positives=fp,

                false_negatives=fn,

                true_negatives=tn,

                churn_loss=float(campaign.churn_loss),

                contact_cost=float(campaign.contact_cost),

                success_rate=float(campaign.success_rate),
            )

            return {

                "campaign_id": campaign_id,

                "evaluated_customers": len(evaluation),

                "actual_churners_selected": tp,

                "non_churners_selected": fp,

                "actual_churners_not_selected": fn,

                **metrics,

                "roi_percentage": metrics["roi"] * 100,

                "evaluation_type": "historical_simulation",
            }