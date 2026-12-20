# Phase 11 — Database Design and Integration

## Objective

Implement a persistent relational database layer for customer information, customer snapshots, churn predictions, model explanations, retention campaigns and observed retention outcomes.

## Technology Stack

- PostgreSQL 18
- SQLAlchemy ORM
- Psycopg 3
- Alembic
- Python-dotenv
- Pandas
- Pytest

## Database Architecture

The application uses the `customer_retention` PostgreSQL database and the dedicated `retention` schema.

A separate `customer_retention_test` database supports isolated integration testing.

Database migration and application runtime responsibilities are separated using two database roles:

- `retention_owner`: schema ownership and database migrations.
- `retention_app`: restricted application operations.

Credentials are loaded from environment variables and excluded from version control.

## Database Schema

| Table | Purpose |
|---|---|
| customers | Unique customer identities |
| customer_snapshots | Customer features and historical observations |
| prediction_batches | Batch prediction execution records |
| churn_predictions | Versioned customer churn predictions |
| prediction_explanations | Grouped feature-level SHAP contributions |
| retention_campaigns | Campaign definitions and business assumptions |
| retention_actions | Prioritized customer retention actions |
| retention_outcomes | Observed intervention outcomes |

The schema uses primary keys, foreign keys, uniqueness constraints, check constraints, indexes and timezone-aware timestamps.

## Application Architecture

The database layer separates configuration, connection management, ORM models, repositories, analytics and business services.

Repositories manage persistence operations. Service classes coordinate prediction, explanation and campaign workflows using transactional session management.

Alembic manages schema evolution.

## Customer Data Ingestion

The original Telco Customer Churn dataset was imported into the database while preserving its training and held-out test partitions.

| Metric | Result |
|---|---:|
| Customers | 7,043 |
| Customer snapshots | 7,043 |
| Training records | 5,634 |
| Test records | 1,409 |
| Observed churners | 1,869 |
| Observed non-churners | 5,174 |
| Missing TotalCharges values | 11 |

The ingestion process validates customer identities, feature values, labels and partition counts.

Repeated ingestion skips existing identical records. Conflicting source records are rejected.

Unknown historical observation dates are stored as null rather than fabricated.

## Prediction Persistence

The database prediction service reuses the frozen production model.

- Model: Optimized Gradient Boosting Classifier
- Model version: 1.0.0
- Feature set: Enhanced
- Calibration: Sigmoid
- Classification threshold: 0.35

Prediction batches preserve customer-level probabilities, classifications, model versions and model checksums.

Batch operations use atomic transactions. Failed transactions are rolled back.

Repeated predictions are preserved as historical records.

## Explanation Persistence

The database stores grouped SHAP feature contributions, feature values, contribution directions and suggested retention actions.

The original interventional explanation implementation encountered an additivity discrepancy during full-partition validation.

The database explanation implementation therefore uses tree-path-dependent TreeSHAP.

- Explanation version: 1.1.0
- Explanation method: tree_path_dependent
- Grouped features: 26
- Held-out batch explanations: 36,634

The revised method passed additivity validation across the complete customer dataset during development.

Prediction model parameters and classification thresholds remain unchanged.

Explanation method and version are stored alongside predictions to preserve provenance.

The original interventional explanation reports remain available as historical artifacts.

## Customer Retention Intelligence

The retention service ranks customers according to expected net benefit.

Expected net benefit = churn probability × retention success rate × churn loss − contact cost.

Only customers with positive expected benefit are eligible, subject to campaign capacity.

Observed churn labels are excluded from customer selection and used separately for retrospective evaluation.

### Business Assumptions

| Parameter | Value |
|---|---:|
| Churn loss | $300 |
| Contact cost | $10 |
| Retention success rate | 30% |
| Campaign capacity | 30% |

### Historical Campaign Results

| Metric | Result |
|---|---:|
| Evaluated customers | 1,409 |
| Selected customers | 422 |
| Actual churners selected | 249 |
| Non-churners selected | 173 |
| Expected retained customers | 74.7 |
| Campaign cost | $4,220 |
| Simulated net savings | $18,190 |
| Simulated ROI | 431.04% |

Campaigns are created in draft status, and retention actions are initially planned.

No actual customer interventions or retention outcomes are fabricated.

## Database Analytics

Reusable analytics functions provide:

- Customer population statistics.
- Prediction batch summaries.
- Ranked high-risk customers.
- Aggregated explanation contributions.
- Retention campaign evaluation.

These functions support the subsequent FastAPI and Streamlit application layers.

## Testing and Validation

Validation includes database configuration, ORM models, feature mapping, database constraints, permissions, transaction management, campaign selection, explanation reconstruction and prediction parity.

Integration tests use a dedicated PostgreSQL test database with transaction rollback isolation.

Aggregate validation reports are stored in `reports/database/`.

Explanation validation metadata is tracked in MLflow.

## Limitations

- The dataset represents historical customer observations rather than a live customer population.
- Retention savings and ROI are simulations based on assumed intervention effectiveness.
- SHAP explanations describe model behavior and do not establish causal relationships.
- Tree-path-dependent and interventional explanations use different reference distributions.
- The original interventional additivity discrepancy's underlying cause remains unconfirmed.
- Notebook rerun safeguards are designed for sequential execution rather than concurrent requests.
- Campaign-to-batch provenance is represented through prediction actions and campaign descriptions.
- Generic contact actions do not constitute personalized treatment-effect optimization.
- Database permissions and validation do not replace production authentication, authorization, backup and monitoring requirements.

## Next Phase

Phase 12 introduces a FastAPI backend that exposes customer information, churn predictions, explanations, business analytics and retention campaign operations through validated REST API endpoints.