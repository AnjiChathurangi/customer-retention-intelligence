# Interactive Dashboard

## 1. Objective

Develop an interactive customer retention intelligence dashboard that connects machine learning predictions, explainable AI, customer analytics and business retention decision support through a REST API.

## 2. Technology Stack

| Technology | Version | Purpose |
|---|---|---|
| Streamlit | 1.68.0 | Interactive frontend |
| Plotly | 7.2.0 | Interactive visualizations |
| HTTPX | 0.29.0 | REST API communication |
| Pandas | Project-pinned version | Tabular data processing |
| Pytest | Project-pinned version | Automated testing |
| Streamlit AppTest | Included with Streamlit | UI interaction testing |

## 3. Architecture

The dashboard follows a layered application architecture.

```text
Streamlit Dashboard
        |
        | HTTP / JSON
        v
FastAPI REST API
        |
        +-- Prediction Service
        +-- Explainability Service
        +-- Customer Analytics
        +-- Retention Service
        |
        v
PostgreSQL and Model Artifacts
```

The dashboard does not directly access the database or load machine learning model artifacts.

## 4. Dashboard Modules

```text
dashboard/
├── __init__.py
├── app.py
├── config.py
├── api_client.py
├── components/
│   ├── __init__.py
│   ├── layout.py
│   ├── charts.py
│   └── customer_form.py
└── views/
    ├── __init__.py
    ├── overview.py
    ├── customers.py
    ├── risk_analytics.py
    ├── prediction.py
    ├── explainability.py
    └── retention.py
```

## 5. Dashboard Features

### Executive Overview

- Customer population KPIs.
- Historical churn distribution.
- Average monthly charges and tenure.
- Deployed model information.
- Classification threshold and explanation version.

### Customer Explorer

- Paginated customer retrieval.
- Page-local customer identifier filtering.
- Individual customer profiles.
- Service subscription information.
- Customer snapshot history.
- Customer selection shared across dashboard pages.

### Risk Analytics

- Dynamic prediction batch selection.
- Predicted churn distribution.
- Customer risk ranking.
- Adjustable minimum probability filter.
- CSV risk report export.
- Aggregated SHAP feature importance.
- Explanation method and version filtering.

### Churn Prediction

- Manual customer input.
- Existing customer prediction.
- CSV batch prediction.
- Customer feature validation.
- Interactive probability visualization.
- Prediction result export.
- Optional database persistence.

### Explainable AI

- Individual customer SHAP explanations.
- Risk-increasing and risk-decreasing factors.
- Suggested retention actions.
- Calibrated log-odds contribution visualization.
- Explanation provenance and reconstruction error.
- Explanation CSV export.

### Retention Campaigns

- Completed prediction batch selection.
- Configurable retention business assumptions.
- Draft campaign creation.
- Prioritized retention actions.
- Historical financial simulation.
- Estimated net savings and return on investment.
- Paginated retention action export.

## 6. Model Configuration

| Parameter | Value |
|---|---|
| Model | Gradient Boosting Classifier |
| Model version | 1.0.0 |
| Feature set | Enhanced |
| Probability calibration | Sigmoid |
| Classification threshold | 0.35 |
| Raw features | 19 |
| Transformed features | 56 |
| Explanation method | Tree-path-dependent SHAP |
| Explanation version | 1.1.0 |

## 7. Application Execution

Start the backend:

```powershell
.\scripts\start_api.ps1
```

Start the dashboard in a separate terminal:

```powershell
.\scripts\start_dashboard.ps1
```

Application URLs:

- Dashboard: http://127.0.0.1:8501
- API documentation: http://127.0.0.1:8000/docs
- API readiness: http://127.0.0.1:8000/api/v1/ready

The backend URL can be configured using the `RETENTION_API_URL` environment variable.

## 8. State Management and Error Handling

Streamlit Session State preserves selected customer profiles, prediction results, explanation results and campaign selections across application interactions.

Read-only overview and system information use time-limited caching.

Database-writing operations are not cached and require explicit user confirmation.

The reusable API client handles HTTP errors, request timeouts, connection failures and invalid JSON responses.

## 9. Historical Business Simulation

The existing held-out test campaign uses the following assumptions:

- Estimated churn loss: $300 per customer.
- Contact cost: $10 per customer.
- Expected retention success rate: 30%.
- Maximum contact capacity: 30%.

| Metric | Result |
|---|---:|
| Evaluated customers | 1,409 |
| Selected customers | 422 |
| Actual churners selected | 249 |
| Expected retained customers | 74.7 |
| Campaign cost | $4,220 |
| Simulated net savings | $18,190 |
| Simulated ROI | 431.04% |

These results represent historical simulations rather than realized financial returns or experimentally verified causal effects.

## 10. Automated Testing

Dashboard tests cover:

- HTTP client behavior.
- Backend failure handling.
- Customer feature validation.
- CSV input validation.
- Visualization data and configuration.
- Campaign source batch identification.
- Streamlit widget interactions.

PostgreSQL integration tests cover prediction batch listing, pagination, stored predictions, explanations and retention campaign operations.

```powershell
python -m pytest tests/dashboard/ -q
```

Full regression testing:

```powershell
$env:RUN_DB_INTEGRATION_TESTS="1"
python -m pytest tests/ -q
Remove-Item Env:RUN_DB_INTEGRATION_TESTS
```

## 11. Limitations and Future Improvements

- The application is designed for local portfolio demonstration.
- Authentication and role-based frontend authorization are not implemented.
- Customer filtering is limited to the displayed page.
- Prediction batch selectors initially retrieve up to 100 completed batches.
- CSV prediction requests support a maximum of 1,000 records.
- Repeated database-writing requests are not protected by idempotency keys.
- Campaign source batch identification depends on the existing description format.
- Retention action exports are paginated.
- Historical retention simulations do not establish causal campaign effectiveness.
- Live customer onboarding, campaign execution and outcome monitoring are outside the current dashboard scope.
- Automated UI tests use mocked API responses and do not replace complete browser-based end-to-end testing.