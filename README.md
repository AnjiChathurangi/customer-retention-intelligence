
# Customer Retention Intelligence Platform

An end-to-end machine learning and business intelligence platform for predicting customer churn, explaining individual predictions and optimizing customer retention decisions.

[![Live Demo](https://img.shields.io/badge/Live_Demo-Streamlit-FF4B4B)](https://customer-retention-intelligence-app.streamlit.app/)
[![CI](https://github.com/AnjiChathurangi/customer-retention-intelligence/actions/workflows/ci.yml/badge.svg)](https://github.com/AnjiChathurangi/customer-retention-intelligence/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.12-blue)
![Coverage](https://img.shields.io/badge/Coverage-80.52%25-green)
![Model](https://img.shields.io/badge/Model-v1.0.0-blue)

## Live Application

**[Launch Customer Retention Intelligence Platform](https://customer-retention-intelligence-app.streamlit.app/)**

The public application uses a synthetic demonstration dataset. Model performance reported below was evaluated separately using the original held-out Telco dataset.

## Project Overview

Customer retention is an important business challenge for subscription-based organizations. This platform combines predictive analytics, explainable AI and business decision support to identify customers with elevated churn risk and prioritize retention interventions.

The project covers the complete machine learning lifecycle, from data acquisition and model experimentation to database integration, software testing and cloud deployment.

## Key Features

- Automated data validation and preprocessing
- Leakage-safe feature engineering pipelines
- Baseline and advanced classification models
- Optuna hyperparameter optimization
- Probability calibration and threshold optimization
- SHAP-based individual and aggregated explanations
- MLflow experiment tracking and model management
- PostgreSQL customer and prediction database
- FastAPI prediction and analytics services
- Interactive Streamlit dashboard
- Customer-level and CSV batch predictions
- Capacity-constrained retention campaign optimization
- Financial impact and ROI simulation
- Automated testing and GitHub Actions CI
- Public cloud deployment

## Application Modules

| Module | Functionality |
|---|---|
| Executive Overview | Customer population metrics and model information |
| Customer Explorer | Customer profiles and snapshot history |
| Risk Analytics | Ranked high-risk customers and aggregated SHAP contributions |
| Churn Prediction | Manual, existing-customer and CSV batch predictions |
| Explainable AI | Individual predictions, feature contributions and suggested actions |
| Retention Campaigns | Prioritized interventions and financial simulations |


## Application Preview

| Executive Overview | Risk Analytics |
|---|---|
| ![Overview](docs/images/overview.png) | ![Risk Analytics](docs/images/risk_analytics.png) |

| Churn Prediction | Explainable AI |
|---|---|
| ![Prediction](docs/images/prediction.png) | ![Explainability](docs/images/explainability.png) |

| Customer Explorer | Retention Campaigns |
|---|---|
| ![Customers](docs/images/customers.png) | ![Retention](docs/images/retention.png) |

## System Architecture

```mermaid
flowchart TD
    A[IBM Telco Customer Churn Dataset] --> B[Data Validation]
    B --> C[Stratified Train-Test Split]
    C --> D[Preprocessing and Feature Engineering]
    D --> E[Model Training and Cross-Validation]
    E --> F[Optuna Optimization]
    F --> G[Calibration and Final Evaluation]
    E --> H[MLflow Tracking]
    F --> H
    G --> I[Versioned Model Artifacts]

    J[GitHub Actions] --> K[Automated Quality Checks]
    K --> L[Regression Testing and Coverage]

    subgraph CLOUD[Streamlit Community Cloud]
        M[Interactive Dashboard] --> N[Embedded FastAPI]
        N --> O[Prediction Service]
        N --> P[SHAP Explanation Service]
        N --> Q[Retention Decision Service]
    end

    I --> O
    I --> P
    O --> R[(Neon PostgreSQL)]
    P --> R
    Q --> R
    N --> R
```

FastAPI can also run independently as an HTTP backend during local development. The public deployment uses an internal ASGI transport to avoid requiring a separate hosting service.

## Dataset

The original model was developed using the IBM Telco Customer Churn sample dataset.

| Property | Value |
|---|---:|
| Customer records | 7,043 |
| Raw predictor features | 19 |
| Engineered features | 7 |
| Transformed enhanced features | 56 |
| Training records | 5,634 |
| Held-out test records | 1,409 |
| Churn rate | 26.54% |

Dataset source: [IBM Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

The original dataset is excluded from version control. See [dataset acquisition instructions](data/raw/README.md).

## Machine Learning Development

The following models were evaluated:

- Dummy Classifier
- Logistic Regression
- Decision Tree
- Random Forest
- Gradient Boosting
- XGBoost
- LightGBM

Hyperparameter optimization was performed using 210 Optuna trials across five model families.

The selected production model is an optimized Gradient Boosting classifier with sigmoid probability calibration and a classification threshold of 0.35.

## Final Model Performance

Evaluation on the original, untouched held-out test partition of 1,409 customers.

| Metric | Result |
|---|---:|
| Accuracy | 77.15% |
| Balanced Accuracy | 75.56% |
| Precision | 55.33% |
| Recall | 72.19% |
| Specificity | 78.94% |
| F1 Score | 0.6265 |
| ROC-AUC | 0.8473 |
| Average Precision | 0.6715 |
| Brier Score | 0.1346 |
| Log Loss | 0.4136 |

Reducing the classification threshold from 0.50 to 0.35 increased churn recall from 52.41% to 72.19%, allowing more potential churners to be identified.

## Explainable AI

The platform uses TreeSHAP to explain churn predictions and identify customer-level risk factors.

Explanation functionality includes:

- Individual feature-level contributions
- Grouped explanations aligned with business features
- Risk-increasing and risk-decreasing factors
- Aggregated risk-factor analysis
- Suggested retention actions
- Prediction reconstruction validation

The deployed explanation method is tree-path-dependent SHAP, version 1.1.0.

SHAP contributions describe model behavior and do not establish causal relationships.

## Business Decision Optimization

Retention campaigns prioritize customers subject to contact costs, expected retention effectiveness and campaign capacity.

Historical simulation assumptions:

| Parameter | Value |
|---|---:|
| Churn loss per customer | $300 |
| Intervention cost | $10 |
| Assumed intervention success rate | 30% |
| Maximum campaign capacity | 30% |

### Held-Out Test Campaign Results

| Metric | Result |
|---|---:|
| Customers evaluated | 1,409 |
| Customers selected | 422 |
| Actual churners selected | 249 |
| Expected retained customers | 74.7 |
| Campaign cost | $4,220 |
| Simulated net savings | $18,190 |
| Simulated ROI | 431.04% |

These figures are retrospective estimates based on historical churn labels and assumed intervention effectiveness. They do not represent realized financial savings.

## Technology Stack

| Layer | Technologies |
|---|---|
| Programming | Python, Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost, LightGBM |
| Optimization | Optuna |
| Explainability | SHAP |
| Experiment Tracking | MLflow |
| Database | PostgreSQL, SQLAlchemy, Psycopg |
| Database Migrations | Alembic |
| Backend | FastAPI, Pydantic, Uvicorn |
| Frontend | Streamlit, Plotly |
| Testing | Pytest, Coverage.py |
| Security and Quality | Bandit, pip-audit |
| CI | GitHub Actions |
| Deployment | Streamlit Community Cloud, Neon |

## Software Quality Assurance

The Phase 14 validated quality baseline includes:

- 1,022 passing automated tests
- 80.52% combined statement and branch coverage
- 100% coverage of data validation, splitting and ingestion modules
- Automated API, dashboard and database integration testing
- Static security analysis
- Dependency vulnerability auditing
- API performance benchmarking
- Database migration consistency checks

GitHub Actions enforces a minimum overall coverage threshold of 80%.

## Cloud Deployment

The public demonstration is hosted using Streamlit Community Cloud and Neon PostgreSQL.

| Demonstration data | Count |
|---|---:|
| Synthetic customers | 300 |
| Customer snapshots | 300 |
| Churn predictions | 300 |
| SHAP explanations | 7,800 |
| Retention campaigns | 1 |
| Planned retention actions | 90 |

Persistent database-changing operations are disabled in public demonstration mode.

The original customer dataset is not uploaded to the public application.

## Repository Structure

```text
customer-retention-intelligence/
├── .github/workflows/
├── dashboard/
├── data/
├── docs/
├── migrations/
├── models/
├── notebooks/
├── reports/
├── scripts/
├── src/
├── tests/
├── requirements.txt
├── requirements-api.txt
├── requirements-dev.txt
└── README.md
```

## Local Development Setup

### 1. Clone the repository

```powershell
git clone https://github.com/AnjiChathurangi/customer-retention-intelligence.git
cd customer-retention-intelligence
```

### 2. Configure the Python environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
```

### 3. Configure PostgreSQL

Create a local PostgreSQL database and the required application and migration roles.

Copy the environment template:

```powershell
Copy-Item .env.example .env
```

Configure your database credentials in `.env`.

Follow the [Database Integration documentation](docs/database_integration.md) for migrations and data ingestion.

### 4. Start FastAPI

```powershell
.\scripts\start_api.ps1
```

API documentation: http://127.0.0.1:8000/docs

### 5. Start the dashboard

In a separate activated terminal:

```powershell
.\scripts\start_dashboard.ps1
```

Dashboard: http://127.0.0.1:8501

### 6. Automated testing

The complete local regression suite requires the prepared training and test partitions, explanation background artifacts and an initialized test database.

```powershell
$env:RUN_DB_INTEGRATION_TESTS="1"

python -m pytest tests/ -q --cov=src --cov=dashboard --cov-report=term-missing --cov-fail-under=80

Remove-Item Env:RUN_DB_INTEGRATION_TESTS
```

GitHub Actions generates isolated synthetic test artifacts for continuous integration without redistributing the original dataset.

## Technical Documentation

- [Project Plan](docs/project_plan.md)
- [Data Preprocessing](docs/preprocessing.md)
- [Baseline Models](docs/baseline_models.md)
- [Advanced Models](docs/advanced_models.md)
- [Model Optimization](docs/model_optimization.md)
- [Explainable AI](docs/model_explainability.md)
- [Experiment Tracking](docs/experiment_tracking.md)
- [Database Integration](docs/database_integration.md)
- [Backend API](docs/backend_api.md)
- [Interactive Dashboard](docs/interactive_dashboard.md)
- [Software Quality Assurance](docs/software_quality.md)
- [Cloud Deployment](docs/deployment.md)
- [Model Card](docs/model_card.md)

## Limitations and Future Improvements

- The model was trained on a static telecommunications dataset.
- Performance may change when applied to different customer populations.
- Retention effectiveness is assumed rather than experimentally verified.
- Explainability does not establish causality.
- Public demonstration records are synthetic.
- Free cloud hosting has resource and availability limitations.
- Future enhancements could include drift monitoring, scheduled retraining,
  authentication, role-based access control and real intervention outcome tracking.

## Author

**Anjana Kuruppuarachchi**

BSc (Hons) Information Technology — Data Science Specialization

Sri Lanka Institute of Information Technology (SLIIT)

Developed as an independent end-to-end Data Science and Machine Learning engineering portfolio project.
