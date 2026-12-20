"""Generate and persist customer churn predictions."""

from datetime import datetime, timezone

import numpy as np

from sqlalchemy import select

from src.prediction import ChurnPredictor

from src.explanation_service import ChurnExplainer

from src.business_explanations import (
    FEATURE_DISPLAY_NAMES,
    RETENTION_ACTIONS,
    format_feature_value,
)

from src.model_config import (
    EXPLANATION_CONTRIBUTION_TOLERANCE,
    EXPLANATION_TOP_N,
)

from src.database.models import CustomerSnapshot

from src.database.connection import session_scope

from src.database.feature_mapping import (
    snapshots_to_dataframe,
)

from src.database.repositories.prediction_repository import (
    PredictionRepository,
)

from src.database.repositories.explanation_repository import (
    ExplanationRepository,
)


class DatabasePredictionService:

    def __init__(
        self,
        session_factory,
        predictor=None,
    ):

        self.session_factory = session_factory

        self.predictor = (
            predictor
            if predictor is not None
            else ChurnPredictor()
        )

        self.explainer = ChurnExplainer(
            predictor=self.predictor,
            explanation_method="tree_path_dependent",
        )

        self.model_sha256 = self.predictor.metadata[
            "model_sha256"
        ]

    def _get_snapshots(self, session, snapshot_ids):

        statement = select(CustomerSnapshot).where(
            CustomerSnapshot.id.in_(snapshot_ids)
        )

        snapshots = list(
            session.scalars(statement)
        )

        mapping = {
            snapshot.id: snapshot
            for snapshot in snapshots
        }

        missing_ids = set(snapshot_ids) - set(mapping)

        if missing_ids:
            raise ValueError(
                f"Unknown snapshot IDs: {sorted(missing_ids)}"
            )

        return [
            mapping[snapshot_id]
            for snapshot_id in snapshot_ids
        ]

    def _build_explanation_records(
        self,
        prediction_id,
        explanation,
        customer_features,
    ):

        contributions = explanation[
            "all_feature_contributions"
        ]

        ranked_factors = {}

        for key in [
            "risk_increasing_factors",
            "risk_decreasing_factors",
        ]:

            for rank, factor in enumerate(
                explanation[key],
                start=1,
            ):

                ranked_factors[factor["feature"]] = rank

        records = []

        for feature, contribution in contributions.items():

            contribution = float(contribution)

            if not np.isfinite(contribution):
                raise ValueError(
                    "Invalid explanation contribution."
                )

            if contribution > 0:
                direction = "Risk increasing"

            elif contribution < 0:
                direction = "Risk decreasing"

            else:
                direction = "Neutral"

            suggested_action = (
                RETENTION_ACTIONS.get(feature)
                if contribution
                > EXPLANATION_CONTRIBUTION_TOLERANCE
                else None
            )

            records.append({

                "prediction_id": prediction_id,

                "feature_name": feature,

                "display_name": FEATURE_DISPLAY_NAMES.get(
                    feature,
                    feature,
                ),

                "feature_value": format_feature_value(
                    feature,
                    customer_features[feature],
                ),

                "contribution": contribution,

                "contribution_unit": explanation[
                    "contribution_unit"
                ],

                "direction": direction,

                "suggested_action": suggested_action,

                "rank": ranked_factors.get(feature),
            })

        return records

    def predict_batch(
        self,
        snapshot_ids,
        batch_name="Customer churn prediction",
        include_explanations=True,
        chunk_size=500,
    ):

        snapshot_ids = list(snapshot_ids)

        if not snapshot_ids:
            raise ValueError(
                "Snapshot IDs cannot be empty."
            )

        if len(snapshot_ids) != len(set(snapshot_ids)):
            raise ValueError(
                "Duplicate snapshot IDs."
            )

        if not isinstance(chunk_size, int) or chunk_size < 1:
            raise ValueError(
                "Invalid chunk size."
            )

        total_explanations = 0

        with session_scope(self.session_factory) as session:

            prediction_repository = PredictionRepository(
                session
            )

            explanation_repository = ExplanationRepository(
                session
            )

            batch = prediction_repository.create_batch(

                batch_name=batch_name,

                status="running",

                model_version=self.predictor.model_version,

                total_records=len(snapshot_ids),

                successful_records=0,

                failed_records=0,

                started_at=datetime.now(timezone.utc),
            )

            prediction_ids = []

            for start in range(
                0,
                len(snapshot_ids),
                chunk_size,
            ):

                chunk_ids = snapshot_ids[
                    start:start + chunk_size
                ]

                snapshots = self._get_snapshots(
                    session,
                    chunk_ids,
                )

                model_input = snapshots_to_dataframe(
                    snapshots
                )

                if include_explanations:

                    results = self.explainer.explain_batch(
                        model_input,
                        top_n=EXPLANATION_TOP_N,
                    )

                    preprocessor = self.explainer.preprocessor

                    cleaned = (
                        preprocessor
                        .named_steps["cleaner"]
                        .transform(model_input)
                    )

                    business_features = (
                        preprocessor
                        .named_steps["feature_engineer"]
                        .transform(cleaned)
                    )

                else:

                    results = (
                        self.predictor
                        .predict_batch(model_input)
                        .to_dict(orient="records")
                    )

                explanation_records = []

                for position, result in enumerate(results):

                    prediction = (
                        prediction_repository.create_prediction(

                            snapshot_id=snapshots[position].id,

                            batch_id=batch.id,

                            churn_probability=float(
                                result["churn_probability"]
                            ),

                            predicted_churn=int(
                                result["predicted_churn"]
                            ),

                            classification_threshold=float(
                                result["classification_threshold"]
                            ),

                            model_version=result["model_version"],

                            registry_version=None,

                            model_sha256=self.model_sha256,

                            explanation_method=result.get(
                                "explanation_method"
                            ),

                            explanation_version=result.get(
                                "explanation_version"
                            ),

                            reference_log_odds=result.get(
                                "reference_log_odds"
                            ),

                            reference_probability_from_log_odds=(
                                result.get(
                                    "reference_probability_from_log_odds"
                                )
                            ),

                            calibrated_log_odds=result.get(
                                "calibrated_log_odds"
                            ),

                            reconstruction_error=result.get(
                                "reconstruction_error"
                            ),
                        )
                    )

                    prediction_ids.append(prediction.id)

                    if include_explanations:

                        explanation_records.extend(

                            self._build_explanation_records(

                                prediction.id,

                                result,

                                business_features.iloc[position],
                            )
                        )

                total_explanations += (
                    explanation_repository.bulk_create(
                        explanation_records
                    )
                )

                batch.successful_records += len(snapshots)

            batch.status = "completed"

            batch.completed_at = datetime.now(
                timezone.utc
            )

            session.flush()

            summary = {

                "batch_id": batch.id,

                "status": batch.status,

                "model_version": batch.model_version,

                "total_records": batch.total_records,

                "successful_records": batch.successful_records,

                "failed_records": batch.failed_records,

                "explanations_inserted": total_explanations,

                "prediction_ids": prediction_ids,
            }

        return summary

    def predict_customer(
        self,
        snapshot_id,
        include_explanations=True,
    ):

        result = self.predict_batch(

            snapshot_ids=[snapshot_id],

            batch_name="Individual customer prediction",

            include_explanations=include_explanations,
        )

        return {

            "batch_id": result["batch_id"],

            "prediction_id": result["prediction_ids"][0],

            "model_version": result["model_version"],

            "explanations_inserted": result[
                "explanations_inserted"
            ],
        }