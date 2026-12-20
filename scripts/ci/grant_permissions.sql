-- Grant application permissions after Alembic migrations.

GRANT SELECT, INSERT ON TABLE
    retention.customers,
    retention.customer_snapshots,
    retention.prediction_batches,
    retention.churn_predictions,
    retention.prediction_explanations,
    retention.retention_campaigns,
    retention.retention_actions,
    retention.retention_outcomes
TO retention_app;

GRANT UPDATE ON TABLE
    retention.customers,
    retention.prediction_batches,
    retention.retention_campaigns,
    retention.retention_actions
TO retention_app;

GRANT USAGE ON ALL SEQUENCES
    IN SCHEMA retention
TO retention_app;