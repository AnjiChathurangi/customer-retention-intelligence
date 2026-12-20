# Phase 12 — FastAPI Backend Development

## Objective

Develop a REST API that exposes customer information, machine learning predictions, explainable AI, risk analytics and retention campaign operations to client applications.

## Technology Stack

| Technology | Version |
|---|---|
| FastAPI | 0.168.1 |
| Uvicorn | 0.57.0 |
| Pydantic | 2.14.4 |
| HTTPX | 0.29.0 |
| PostgreSQL | 18 |
| SQLAlchemy | 2.1.10 |

## Architecture

The backend uses a modular architecture consisting of API configuration, Pydantic schemas, routers, dependency injection, centralized exception handling and application lifecycle management.

The API reuses the existing machine learning, database, explainability and retention service layers.

The application initializes the database connection pool, prediction model and explanation service during startup and releases database resources during shutdown.

Shared inference operations are protected by a process-local threading lock.

## Directory Structure

```text
src/api/
├── __init__.py
├── main.py
├── config.py
├── dependencies.py
├── errors.py
├── schemas/
│   ├── customer.py
│   ├── prediction.py
│   ├── explanation.py
│   └── retention.py
└── routers/
    ├── health.py
    ├── customers.py
    ├── predictions.py
    ├── explanations.py
    ├── analytics.py
    └── retention.py
```

## Starting the API

From the project root, activate the Python virtual environment and execute:

```powershell
.\scripts\start_api.ps1
```

The API is available at http://127.0.0.1:8000.

Interactive documentation:

- Swagger UI: http://127.0.0.1:8000/docs
- ReDoc: http://127.0.0.1:8000/redoc
- OpenAPI specification: http://127.0.0.1:8000/openapi.json

## API Endpoints

All versioned endpoints use the `/api/v1` prefix.

| Method | Endpoint | Description |
|---|---|---|
| GET | /health | Application liveness |
| GET | /ready | Resource readiness |
| GET | /model/info | Model and explanation metadata |
| GET | /customers | Paginated customer retrieval |
| GET | /customers/{customer_id} | Customer details |
| GET | /customers/{customer_id}/snapshots | Customer history |
| POST | /predictions/single | Single customer prediction |
| POST | /predictions/batch | Batch prediction |
| POST | /predictions/stored | Generate and persist prediction |
| GET | /predictions/{prediction_id} | Retrieve stored prediction |
| POST | /explanations/single | Generate customer explanation |
| GET | /predictions/{prediction_id}/explanations | Retrieve stored explanations |
| GET | /analytics/overview | Customer population statistics |
| GET | /analytics/batches/{batch_id} | Prediction batch statistics |
| GET | /analytics/high-risk | Ranked high-risk customers |
| GET | /analytics/risk-factors | Aggregated risk factors |
| POST | /retention/campaigns | Create retention campaign |
| GET | /retention/campaigns | List campaigns |
| GET | /retention/campaigns/{campaign_id} | Campaign details |
| GET | /retention/campaigns/{campaign_id}/actions | Campaign actions |
| GET | /retention/campaigns/{campaign_id}/evaluation | Historical campaign simulation |
| GET | `/api/v1/analytics/batches` | List completed prediction batches with pagination |

## Prediction Model

- Model: Optimized Gradient Boosting Classifier
- Model version: 1.0.0
- Feature set: Enhanced
- Classification threshold: 0.35
- Raw input features: 19
- Transformed features: 56
- Explanation method: tree_path_dependent
- Explanation version: 1.1.0
- Grouped explanation features: 26

Single and batch prediction endpoints do not persist records.

Stored prediction requests persist prediction results and optionally their explanations.

## Input Validation

Pydantic schemas enforce required features, numerical constraints, categorical string validation, pagination limits and batch-size restrictions.

Unexpected model input fields are rejected.

The maximum prediction batch size is 1,000 customers, and the maximum page size is 100 records.

## Error Handling

The API uses standard HTTP status codes and centralized exception handlers.

Unexpected internal exceptions and database errors return controlled error messages rather than internal stack traces or database statements.

## Retention Campaigns

Campaign creation uses the existing expected-net-benefit prioritization service.

Campaigns are created in draft status, and selected customer actions are initially planned.

Historical evaluation uses observed churn labels separately from campaign selection.

Historical campaign savings and ROI represent simulations, not realized financial returns.

## Testing

Run the API smoke-test script while the server is running:

```powershell
python scripts/validate_api.py
```

Run API schema and endpoint tests:

```powershell
python -m pytest tests/api/ -q
```

Run PostgreSQL integration tests:

```powershell
$env:RUN_DB_INTEGRATION_TESTS = "1"
python -m pytest tests/integration/test_api_integration.py -v
Remove-Item Env:RUN_DB_INTEGRATION_TESTS
```

Database integration tests use the dedicated customer_retention_test database and transaction rollback isolation.

## Limitations

- The API is intended for local development and portfolio demonstration.
- Authentication, authorization, HTTPS and rate limiting are not implemented.
- The production model is loaded from a trusted local artifact.
- Inference is serialized within each application process.
- Production concurrency and load testing remain future work.
- Request-level idempotency is not implemented for write operations.
- Analytics endpoints currently use dictionary-based response contracts.
- Historical campaign evaluation is not a causal estimate of intervention effectiveness.
- The API does not yet provide a complete live customer onboarding or campaign execution workflow.

## Next Phase

Phase 13 introduces a Streamlit dashboard that consumes the REST API and presents customer analytics, predictions, explanations and retention recommendations through an interactive interface.