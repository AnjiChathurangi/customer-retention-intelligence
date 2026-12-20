
# Phase 15 — Cloud Deployment and Continuous Integration

## Objective

Deploy the Customer Retention Intelligence Platform as a publicly accessible, zero-cost portfolio demonstration.

## Deployment Architecture

The cloud application uses:

- Streamlit Community Cloud for application hosting.
- Neon PostgreSQL for persistent demonstration data.
- Embedded FastAPI for API routing and business services.
- HTTPX ASGI transport for internal application requests.
- GitHub Actions for continuous integration.

## Deployment URL

https://customer-retention-intelligence-app.streamlit.app/

## Architectural Decision

A separate backend hosting service and local Docker installation were not required for the final deployment.

The public application uses the existing FastAPI application internally, preserving API schemas, validation, exception handling, prediction services and database access.

Independent FastAPI execution remains supported for local development.

## Database Initialization

The demonstration database was provisioned using:

- scripts/deployment/configure_neon_database.py
- scripts/deployment/seed_neon_demo.py

Alembic manages database migrations.

The cloud demonstration contains 300 synthetic customers, 300 predictions, 7,800 SHAP explanation records, one retention campaign and 90 planned retention actions.

The synthetic dataset is used exclusively for application demonstration.

## Deployment Configuration

| Setting | Value |
|---|---|
| Hosting platform | Streamlit Community Cloud |
| Python version | 3.12 |
| Git branch | main |
| Application entry point | dashboard/app.py |
| Dependencies | dashboard/requirements.txt |
| Model version | 1.0.0 |
| Explanation version | 1.1.0 |

## Environment Variables

The following settings are configured through Streamlit Cloud secrets:

- RETENTION_EMBEDDED_API
- RETENTION_DEMO_MODE
- RETENTION_DATA_SOURCE
- DB_HOST
- DB_PORT
- DB_NAME
- DB_SCHEMA
- DB_USER
- DB_PASSWORD
- PGSSLMODE
- PGCHANNELBINDING

Passwords and database connection credentials must never be committed to Git.

## Demonstration Security

Public demonstration mode restricts persistent prediction creation and retention campaign creation.

Stateless prediction and explanation requests remain available.

The demonstration uses a restricted PostgreSQL application role rather than the database administrator or migration-owner role.

These controls provide portfolio-level protection and are not a substitute for production authentication, authorization and rate limiting.

## Continuous Integration

GitHub Actions performs:

- Dependency consistency verification
- Python source compilation
- Static security analysis
- Dependency vulnerability auditing
- PostgreSQL test database initialization
- Alembic migration validation
- Synthetic test artifact generation
- Automated regression testing
- Minimum 80% coverage enforcement
- Quality report generation

The public application is connected to the GitHub repository through Streamlit Community Cloud.

## Deployment Validation

The deployed application was verified on December 20, 2026.

The following were confirmed through live application inspection:

- Backend connectivity
- Executive overview with 300 customers
- Customer retrieval
- Risk analytics with 300 predictions
- Individual churn prediction
- Live SHAP explanation generation
- Existing retention campaign retrieval
- Removal of repetitive demonstration notifications

## Deployment Limitations

- The hosted FastAPI application does not expose a separate public API URL.
- Free hosting may suspend inactive applications or impose resource limits.
- Demonstration customer records and observed outcomes are synthetic.
- Persistent public database writes are disabled.
- Docker-based local deployment was not implemented in the final configuration.
- Cloud availability, load handling and production-grade security require further validation.

## Final Status

The Customer Retention Intelligence Platform has been successfully deployed as a publicly accessible portfolio demonstration.
