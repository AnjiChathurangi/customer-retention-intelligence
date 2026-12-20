"""SQLAlchemy ORM models for customer retention."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    Double,
    ForeignKey,
    Identity,
    Index,
    Integer,
    MetaData,
    Numeric,
    SmallInteger,
    String,
    Text,
    UniqueConstraint,
    func,
)

from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    mapped_column,
    relationship,
)


SCHEMA = "retention"


NAMING_CONVENTION = {
    "ix": "ix_%(table_name)s_%(column_0_name)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": (
        "fk_%(table_name)s_%(column_0_name)s_"
        "%(referred_table_name)s"
    ),
    "pk": "pk_%(table_name)s",
}


class Base(DeclarativeBase):
    """Base class for database ORM models."""

    metadata = MetaData(
        schema=SCHEMA,
        naming_convention=NAMING_CONVENTION,
    )

class Customer(Base):
    """Permanent customer identity."""

    __tablename__ = "customers"

    __table_args__ = (
        CheckConstraint(
            "length(trim(customer_id)) > 0",
            name="customer_id_nonempty",
        ),
    )

    id: Mapped[int] = mapped_column(
        BigInteger,
        Identity(),
        primary_key=True,
    )

    customer_id: Mapped[str] = mapped_column(
        String(50),
        unique=True,
        nullable=False,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
    )

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
    )

    snapshots: Mapped[list[CustomerSnapshot]] = relationship(
        back_populates="customer",
        passive_deletes="all",
    )

class CustomerSnapshot(Base):
    """Historical customer feature snapshot."""

    __tablename__ = "customer_snapshots"

    __table_args__ = (

        CheckConstraint(
            "senior_citizen IN (0, 1)",
            name="senior_citizen_binary",
        ),

        CheckConstraint(
            "tenure >= 0",
            name="tenure_nonnegative",
        ),

        CheckConstraint(
            "monthly_charges >= 0 "
            "AND monthly_charges < 'Infinity'::numeric",
            name="monthly_charges_valid",
        ),

        CheckConstraint(
            "(total_charges IS NULL AND tenure = 0) "
            "OR (total_charges IS NOT NULL "
            "AND total_charges >= 0 "
            "AND total_charges < 'Infinity'::numeric)",
            name="total_charges_valid",
        ),

        CheckConstraint(
            "dataset_partition IS NULL "
            "OR dataset_partition IN ('train', 'test')",
            name="dataset_partition_valid",
        ),

        Index(
            "ix_customer_snapshots_customer_created",
            "customer_id",
            "created_at",
        ),
    )

    id: Mapped[int] = mapped_column(
        BigInteger,
        Identity(),
        primary_key=True,
    )

    customer_id: Mapped[int] = mapped_column(
        ForeignKey(
            "retention.customers.id",
            ondelete="RESTRICT",
        ),
        nullable=False,
    )

    gender: Mapped[str] = mapped_column(String(20))

    senior_citizen: Mapped[int] = mapped_column(
        SmallInteger
    )

    partner: Mapped[str] = mapped_column(String(10))

    dependents: Mapped[str] = mapped_column(String(10))

    tenure: Mapped[int] = mapped_column(Integer)

    phone_service: Mapped[str] = mapped_column(String(10))

    multiple_lines: Mapped[str] = mapped_column(String(30))

    internet_service: Mapped[str] = mapped_column(String(30))

    online_security: Mapped[str] = mapped_column(String(30))

    online_backup: Mapped[str] = mapped_column(String(30))

    device_protection: Mapped[str] = mapped_column(String(30))

    tech_support: Mapped[str] = mapped_column(String(30))

    streaming_tv: Mapped[str] = mapped_column(String(30))

    streaming_movies: Mapped[str] = mapped_column(String(30))

    contract: Mapped[str] = mapped_column(String(30))

    paperless_billing: Mapped[str] = mapped_column(String(10))

    payment_method: Mapped[str] = mapped_column(String(50))

    monthly_charges: Mapped[Decimal] = mapped_column(
        Numeric()
    )

    total_charges: Mapped[Decimal | None] = mapped_column(
        Numeric(),
        nullable=True,
    )

    snapshot_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True)
    )

    data_source: Mapped[str] = mapped_column(
        String(50)
    )

    observed_churn: Mapped[bool | None] = mapped_column(
        Boolean
    )

    dataset_partition: Mapped[str | None] = mapped_column(
        String(20)
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
    )

    customer: Mapped[Customer] = relationship(
        back_populates="snapshots"
    )

    predictions: Mapped[list[ChurnPrediction]] = relationship(
        back_populates="snapshot",
        passive_deletes="all",
    )

class PredictionBatch(Base):
    """Metadata for bulk prediction operations."""

    __tablename__ = "prediction_batches"

    __table_args__ = (

        CheckConstraint(
            "status IN ("
            "'pending', 'running', 'completed', "
            "'partially_completed', 'failed')",
            name="status_valid",
        ),

        CheckConstraint(
            "total_records >= 0 "
            "AND successful_records >= 0 "
            "AND failed_records >= 0",
            name="record_counts_nonnegative",
        ),

        CheckConstraint(
            "successful_records + failed_records "
            "<= total_records",
            name="record_counts_consistent",
        ),

        CheckConstraint(
            "status NOT IN "
            "('completed', 'partially_completed', 'failed') "
            "OR completed_at IS NOT NULL",
            name="terminal_status_timestamp",
        ),

        CheckConstraint(
            "completed_at IS NULL "
            "OR (started_at IS NOT NULL "
            "AND completed_at >= started_at)",
            name="timestamps_consistent",
        ),
    )

    id: Mapped[int] = mapped_column(
        BigInteger,
        Identity(),
        primary_key=True,
    )

    batch_name: Mapped[str] = mapped_column(String(150))

    status: Mapped[str] = mapped_column(
        String(20),
        server_default="pending",
    )

    model_version: Mapped[str] = mapped_column(String(30))

    total_records: Mapped[int] = mapped_column(Integer)

    successful_records: Mapped[int] = mapped_column(
        Integer,
        server_default="0",
    )

    failed_records: Mapped[int] = mapped_column(
        Integer,
        server_default="0",
    )

    started_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True)
    )

    completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True)
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
    )

    predictions: Mapped[list[ChurnPrediction]] = relationship(
        back_populates="batch",
        passive_deletes="all",
    )


class ChurnPrediction(Base):
    """Persisted customer churn prediction."""

    __tablename__ = "churn_predictions"

    __table_args__ = (

        CheckConstraint(
            "churn_probability BETWEEN 0 AND 1",
            name="probability_valid",
        ),

        CheckConstraint(
            "classification_threshold BETWEEN 0 AND 1",
            name="threshold_valid",
        ),

        CheckConstraint(
            "predicted_churn IN (0, 1)",
            name="classification_binary",
        ),

        CheckConstraint(
            "predicted_churn = CASE "
            "WHEN churn_probability >= classification_threshold "
            "THEN 1 ELSE 0 END",
            name="classification_consistent",
        ),

        CheckConstraint(
            "model_sha256 ~ '^[0-9a-f]{64}$'",
            name="model_checksum_valid",
        ),

        CheckConstraint(
            "reference_probability_from_log_odds IS NULL "
            "OR reference_probability_from_log_odds "
            "BETWEEN 0 AND 1",
            name="reference_probability_valid",
        ),

        CheckConstraint(
            "reconstruction_error IS NULL "
            "OR (reconstruction_error >= 0 "
            "AND reconstruction_error < 'Infinity'::float8)",
            name="reconstruction_error_valid",
        ),

        Index(
            "ix_churn_predictions_snapshot_time",
            "snapshot_id",
            "predicted_at",
        ),

        Index(
            "ix_churn_predictions_risk",
            "churn_probability",
        ),

        Index(
            "ix_churn_predictions_batch",
            "batch_id",
        ),
    )

    id: Mapped[int] = mapped_column(
        BigInteger,
        Identity(),
        primary_key=True,
    )

    snapshot_id: Mapped[int] = mapped_column(
        ForeignKey(
            "retention.customer_snapshots.id",
            ondelete="RESTRICT",
        )
    )

    batch_id: Mapped[int | None] = mapped_column(
        ForeignKey(
            "retention.prediction_batches.id",
            ondelete="RESTRICT",
        )
    )

    churn_probability: Mapped[float] = mapped_column(Double)

    predicted_churn: Mapped[int] = mapped_column(SmallInteger)

    classification_threshold: Mapped[float] = mapped_column(
        Double
    )

    model_version: Mapped[str] = mapped_column(String(30))

    registry_version: Mapped[str | None] = mapped_column(
        String(30)
    )

    model_sha256: Mapped[str] = mapped_column(String(64))

    explanation_method: Mapped[str | None] = mapped_column(
    String(30),
    nullable=True,
)

    explanation_version: Mapped[str | None] = mapped_column(
        String(30),
        nullable=True,
    )

    reference_log_odds: Mapped[float | None] = mapped_column(
        Double
    )

    reference_probability_from_log_odds: Mapped[
        float | None
    ] = mapped_column(Double)

    calibrated_log_odds: Mapped[float | None] = mapped_column(
        Double
    )

    reconstruction_error: Mapped[float | None] = mapped_column(
        Double
    )

    predicted_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
    )

    snapshot: Mapped[CustomerSnapshot] = relationship(
        back_populates="predictions"
    )

    batch: Mapped[PredictionBatch | None] = relationship(
        back_populates="predictions"
    )

    explanations: Mapped[
        list[PredictionExplanation]
    ] = relationship(
        back_populates="prediction",
        passive_deletes="all",
    )

    retention_actions: Mapped[list[RetentionAction]] = relationship(
        back_populates="prediction",
        passive_deletes="all",
    )

    @property
    def prediction_label(self) -> str:
        """Return the human-readable classification."""

        return (
            "Churn"
            if self.predicted_churn == 1
            else "No Churn"
        )


class PredictionExplanation(Base):
    """Grouped SHAP feature contribution."""

    __tablename__ = "prediction_explanations"

    __table_args__ = (

        UniqueConstraint(
            "prediction_id",
            "feature_name",
        ),

        CheckConstraint(
            "contribution > '-Infinity'::float8 "
            "AND contribution < 'Infinity'::float8",
            name="contribution_finite",
        ),

        CheckConstraint(
            "(direction = 'Risk increasing' "
            "AND contribution > 0) "
            "OR (direction = 'Risk decreasing' "
            "AND contribution < 0) "
            "OR (direction = 'Neutral' "
            "AND contribution = 0)",
            name="direction_consistent",
        ),

        CheckConstraint(
            "rank IS NULL OR rank > 0",
            name="rank_valid",
        ),

        Index(
            "ix_prediction_explanations_prediction",
            "prediction_id",
        ),
    )

    id: Mapped[int] = mapped_column(
        BigInteger,
        Identity(),
        primary_key=True,
    )

    prediction_id: Mapped[int] = mapped_column(
        ForeignKey(
            "retention.churn_predictions.id",
            ondelete="RESTRICT",
        )
    )

    feature_name: Mapped[str] = mapped_column(String(100))

    display_name: Mapped[str] = mapped_column(String(150))

    feature_value: Mapped[str | None] = mapped_column(Text)

    contribution: Mapped[float] = mapped_column(Double)

    contribution_unit: Mapped[str] = mapped_column(String(50))

    direction: Mapped[str] = mapped_column(String(30))

    suggested_action: Mapped[str | None] = mapped_column(Text)

    rank: Mapped[int | None] = mapped_column(Integer)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
    )

    prediction: Mapped[ChurnPrediction] = relationship(
        back_populates="explanations"
    )


class RetentionCampaign(Base):
    """Retention campaign configuration."""

    __tablename__ = "retention_campaigns"

    __table_args__ = (

        CheckConstraint(
            "status IN "
            "('draft', 'active', 'completed', 'cancelled')",
            name="status_valid",
        ),

        CheckConstraint(
            "churn_loss >= 0 "
            "AND churn_loss < 'Infinity'::numeric "
            "AND contact_cost >= 0 "
            "AND contact_cost < 'Infinity'::numeric",
            name="costs_valid",
        ),

        CheckConstraint(
            "success_rate BETWEEN 0 AND 1",
            name="success_rate_valid",
        ),

        CheckConstraint(
            "capacity BETWEEN 0 AND 1",
            name="capacity_valid",
        ),
    )

    id: Mapped[int] = mapped_column(
        BigInteger,
        Identity(),
        primary_key=True,
    )

    campaign_name: Mapped[str] = mapped_column(String(150))

    description: Mapped[str | None] = mapped_column(Text)

    status: Mapped[str] = mapped_column(
        String(20),
        server_default="draft",
    )

    churn_loss: Mapped[Decimal] = mapped_column(
        Numeric(12, 2),
        server_default="300.00",
    )

    contact_cost: Mapped[Decimal] = mapped_column(
        Numeric(12, 2),
        server_default="10.00",
    )

    success_rate: Mapped[Decimal] = mapped_column(
        Numeric(8, 6),
        server_default="0.30",
    )

    capacity: Mapped[Decimal] = mapped_column(
        Numeric(8, 6),
        server_default="0.30",
    )

    started_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True)
    )

    completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True)
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
    )

    actions: Mapped[list[RetentionAction]] = relationship(
        back_populates="campaign",
        passive_deletes="all",
    )


class RetentionAction(Base):
    """Planned or executed retention intervention."""

    __tablename__ = "retention_actions"

    __table_args__ = (

        UniqueConstraint(
            "campaign_id",
            "prediction_id",
        ),

        CheckConstraint(
            "status IN ("
            "'planned', 'scheduled', 'executed', "
            "'cancelled', 'failed')",
            name="status_valid",
        ),

        CheckConstraint(
            "priority_rank > 0",
            name="priority_rank_valid",
        ),

        CheckConstraint(
            "expected_net_benefit > '-Infinity'::numeric "
            "AND expected_net_benefit < 'Infinity'::numeric",
            name="expected_benefit_finite",
        ),

        CheckConstraint(
            "actual_contact_cost IS NULL "
            "OR (actual_contact_cost >= 0 "
            "AND actual_contact_cost < 'Infinity'::numeric)",
            name="actual_cost_valid",
        ),

        CheckConstraint(
            "status <> 'executed' "
            "OR executed_at IS NOT NULL",
            name="execution_timestamp_required",
        ),

        Index(
            "ix_retention_actions_campaign_priority",
            "campaign_id",
            "priority_rank",
        ),

        Index(
            "ix_retention_actions_prediction",
            "prediction_id",
        ),
    )

    id: Mapped[int] = mapped_column(
        BigInteger,
        Identity(),
        primary_key=True,
    )

    campaign_id: Mapped[int] = mapped_column(
        ForeignKey(
            "retention.retention_campaigns.id",
            ondelete="RESTRICT",
        )
    )

    prediction_id: Mapped[int] = mapped_column(
        ForeignKey(
            "retention.churn_predictions.id",
            ondelete="RESTRICT",
        )
    )

    action_type: Mapped[str] = mapped_column(String(50))

    status: Mapped[str] = mapped_column(
        String(20),
        server_default="planned",
    )

    priority_rank: Mapped[int] = mapped_column(Integer)

    expected_net_benefit: Mapped[Decimal] = mapped_column(
        Numeric(12, 2)
    )

    actual_contact_cost: Mapped[Decimal | None] = mapped_column(
        Numeric(12, 2)
    )

    notes: Mapped[str | None] = mapped_column(Text)

    scheduled_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True)
    )

    executed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True)
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
    )

    campaign: Mapped[RetentionCampaign] = relationship(
        back_populates="actions"
    )

    prediction: Mapped[ChurnPrediction] = relationship(
        back_populates="retention_actions"
    )

    outcomes: Mapped[list[RetentionOutcome]] = relationship(
        back_populates="action",
        passive_deletes="all",
    )


class RetentionOutcome(Base):
    """Observed customer retention outcome."""

    __tablename__ = "retention_outcomes"

    __table_args__ = (

        CheckConstraint(
            "outcome_status IN ("
            "'retained', 'churned', 'unknown')",
            name="outcome_status_valid",
        ),

        CheckConstraint(
            "(outcome_status = 'retained' "
            "AND observed_churn IS FALSE) "
            "OR (outcome_status = 'churned' "
            "AND observed_churn IS TRUE) "
            "OR (outcome_status = 'unknown' "
            "AND observed_churn IS NULL)",
            name="outcome_consistent",
        ),

        Index(
            "ix_retention_outcomes_action_time",
            "action_id",
            "observed_at",
        ),
    )

    id: Mapped[int] = mapped_column(
        BigInteger,
        Identity(),
        primary_key=True,
    )

    action_id: Mapped[int] = mapped_column(
        ForeignKey(
            "retention.retention_actions.id",
            ondelete="RESTRICT",
        )
    )

    outcome_status: Mapped[str] = mapped_column(String(30))

    observed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True)
    )

    observed_churn: Mapped[bool | None] = mapped_column(Boolean)

    notes: Mapped[str | None] = mapped_column(Text)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
    )

    action: Mapped[RetentionAction] = relationship(
        back_populates="outcomes"
    )


