# Customer Retention Intelligence Platform — Project Plan

## Project Objective

Develop a reproducible, end-to-end customer retention intelligence platform that combines customer churn prediction, explainable machine learning and business decision support.

## Development Roadmap

| Phase | Development Stage | Status |
|---|---|---|
| 01 | Business Problem and Project Planning | Completed |
| 02 | Environment Setup and Data Acquisition | Completed |
| 03 | Data Understanding and Quality Assessment | Completed |
| 04 | Exploratory Data Analysis | Completed |
| 05 | Preprocessing and Feature Engineering | Completed |
| 06 | Baseline Machine Learning Models | Completed |
| 07 | Advanced Machine Learning Models | Completed |
| 08 | Model Optimization and Final Evaluation | Completed |
| 09 | Explainable AI | Completed |
| 10 | Experiment Tracking and Model Management | Completed |
| 11 | Database Design and Integration | Completed |
| 12 | Backend API Development | Completed |
| 13 | Interactive Dashboard Development | Completed |
| 14 | Software Testing and Quality Assurance | Completed |
| 15 | Containerization and CI/CD | Completed |
| 16 | Documentation and Portfolio Preparation | Completed |

## Phase 01 — Business Problem and Project Planning

- Defined the business problem.
- Selected the telecommunications domain.
- Identified customer churn as a binary classification problem.
- Selected the IBM Telco Customer Churn dataset.
- Defined the proposed system architecture.
- Identified candidate machine learning models.
- Established model evaluation strategies.
- Defined the proposed technology stack.

## Phase 02 — Environment Setup and Data Acquisition

- Environment verification
- Project directory creation
- Python virtual environment configuration
- Dependency management
- Initial library installation
- Project folder structure creation
- Git ignore configuration
- Git repository initialization
- Dataset acquisition
- Jupyter notebook configuration
- Initial project documentation
- GitHub repository creation and first commit

## Technical Decisions

| Decision | Reason |
|---|---|
| Python 3.12.3 | Consistent development environment |
| Python virtual environment | Dependency isolation |
| Pinned dependencies | Improved reproducibility |
| Pathlib | Portable filesystem paths |
| Separate raw and processed data | Data integrity and reproducibility |
| SHA-256 dataset fingerprint | Dataset version identification |
| Numbered Jupyter notebooks | Organized experimental workflow |
| Reusable Python modules | Maintainability and application integration |
| Exclude credentials from Git | Security |
| Exclude generated artifacts from Git | Repository maintainability |
| Exclude raw dataset from Git | Redistribution permissions not independently verified |

## Machine Learning Principles

- Prevent data leakage.
- Separate training and final test datasets.
- Fit learned preprocessing transformations on training data only.
- Use appropriate cross-validation strategies.
- Evaluate multiple classification metrics.
- Select models based on predictive performance and business requirements.
- Evaluate probability calibration and decision thresholds.
- Distinguish model explanations from causal conclusions.
- Maintain reproducible experiment records.

### Phase 03 — Data Understanding and Quality Assessment

- Dataset schema and feature understanding
- Data types and variable classification
- Missing values and hidden missing values
- uplicate records and identifier validation
- Categorical consistency checks
- Numerical statistical summaries
- Business validation rules
- Outlier identification
- Target variable and class imbalance
- Potential data leakage assessment
- Reusable data validation module
- Data quality report and GitHub commit

## Phase 04 — Exploratory Data Analysis

- Stratified train-test splitting
- Dataset partition integrity validation
- Training and testing class distribution analysis
- Training dataset preparation for exploratory analysis
- Target variable distribution analysis
- Numerical feature distribution analysis
- Categorical feature distribution analysis
- Univariate and bivariate analysis
- Customer tenure and churn analysis
- Customer service subscription analysis
- Contract and payment method analysis
- Customer segmentation analysis
- Reusable data visualization functions
- Identification of churn-related patterns
- Identification of feature engineering opportunities
- EDA documentation and GitHub commit

## Phase 05 — Preprocessing and Feature Engineering

- Raw predictor feature configuration
- Reusable customer data cleaning transformer
- Conditional missing value imputation
- Numerical and categorical input validation
- Domain-specific feature engineering
- Baseline and enhanced feature set creation
- Centralized feature group configuration
- Categorical one-hot encoding
- Numerical standardization
- Binary feature passthrough
- Previously unseen category handling
- ColumnTransformer integration
- Reusable Scikit-learn preprocessing pipelines
- Configurable numerical scaling
- Fitted-state validation
- Feature name propagation
- Estimator cloning validation
- Automated unit and integration testing using Pytest
- Pipeline serialization and restoration using Joblib
- Single-customer and batch inference validation
- Data leakage prevention
- Preprocessing technical documentation
- Final validation and GitHub commit

## Phase 06 — Baseline Machine Learning Models

- Training data preparation and target encoding
- Reusable model training framework
- Classification evaluation framework
- Stratified cross-validation
- Baseline model development
- Class imbalance handling
- Feature engineering comparison
- Model performance comparison
- Out-of-fold prediction analysis
- Customer-level and segment-level error analysis
- Preliminary customer risk segmentation
- Experiment report generation
- Automated model testing
- Technical documentation

### Phase 07 — Advanced Machine Learning Models

- Implemented Random Forest, Gradient Boosting, XGBoost and LightGBM.
- Evaluated 19 configurations across seven model families.
- Generated out-of-fold predictions for 15 configurations.
- Compared predictive performance, generalization and training efficiency.
- Evaluated feature engineering and class weighting impact.
- Conducted preliminary business cost analysis.
- Generated advanced model comparison reports.
- Successfully passed all 148 automated tests.

Detailed documentation: [Advanced Models](advanced_models.md)

### Phase 08 — Model Optimization and Final Evaluation

- Optuna hyperparameter optimization
- Optimized model comparison
- Overfitting analysis
- Probability calibration
- Classification threshold optimization
- Business decision and capacity optimization
- Business sensitivity analysis
- Final production model selection
- Held-out test evaluation
- Model serialization and metadata management
- Reusable production inference service
- Automated testing (245 tests passed)
- Model optimization documentation

### Phase 09 — Explainable AI

- Implemented SHAP-based global and individual model explanations.
- Completed feature importance and feature dependence analysis.
- Implemented calibrated log-odds and probability-space explanations.
- Developed business-friendly retention recommendations.
- Implemented a reusable production explanation service.
- Created and validated explanation background artifacts.
- Completed automated testing with 326 passing tests.
- Completed explainability documentation.


### Phase 10 — Experiment Tracking and Model Management

- Established a persistent MLflow tracking server.
- Integrated historical machine learning experiments.
- Archived hyperparameter optimization results.
- Tracked calibration and business decision policies.
- Packaged the production model using MLflow PyFunc.
- Implemented model registration and version management.
- Integrated SHAP explainability artifacts.
- Validated independent model loading.
- Promoted the validated model to champion.
- Verified artifact integrity and prediction parity.
- Completed 448 automated tests successfully.

**Documentation:** [Experiment Tracking](experiment_tracking.md)


### Phase 11 — Database Design and Integration

- PostgreSQL database and role configuration.
- SQLAlchemy ORM and Alembic migrations.
- Customer data ingestion and validation.
- Prediction and explanation persistence.
- Customer risk analytics and retention campaigns.
- Database integration testing.
- Database documentation and validation reports.

**Documentation:** [Database Integration](database_integration.md)


### Phase 12 — Backend API Development

- FastAPI application architecture and lifecycle management.
- Pydantic request and response schemas.
- Customer and prediction endpoints.
- Explainability and business analytics endpoints.
- Retention campaign management endpoints.
- Centralized error handling.
- Automated API and database integration testing.
- API documentation and validation scripts.

**Documentation:** [Backend API Development](backend_api.md)


## Phase 13 — Interactive Dashboard Development

- Streamlit frontend architecture and modular navigation.
- Reusable REST API client and error handling.
- Executive customer analytics dashboard.
- Customer exploration and snapshot history.
- Prediction batch selection and customer risk analytics.
- Individual and CSV batch churn prediction.
- Interactive SHAP explanations and retention recommendations.
- Retention campaign planning and financial simulation.
- Session state management and reusable visualization components.
- Automated dashboard and API integration testing.
- Dashboard technical documentation.

**Documentation:** [Interactive Dashboard](interactive_dashboard.md)

## Phase 14 — Software Quality Assurance and Performance Benchmarking

- Implemented comprehensive unit, integration, API and dashboard testing.
- Successfully executed 1,022 automated tests.
- Increased overall code coverage from 67.10% to 80.52%.
- Achieved 100% coverage for data validation, data splitting and database ingestion.
- Established an 80% minimum code coverage quality gate.
- Completed static security analysis and dependency vulnerability auditing.
- Completed API performance benchmarking, achieving five of six defined latency targets.
- Verified dependency consistency, source compilation and database migration consistency.
- Generated reproducible software quality and performance reports.
- Documented quality assurance procedures, results and limitations.

**Documentation:** [Software Quality Assurance](software_quality.md)

## Phase 15 — Cloud Deployment and CI/CD

- Implemented GitHub Actions automated quality assurance.
- Configured PostgreSQL integration testing in CI.
- Established an 80% minimum code coverage threshold.
- Provisioned a Neon cloud PostgreSQL database.
- Configured database roles, permissions and migrations.
- Generated 300 synthetic demonstration customers.
- Persisted 300 predictions and 7,800 SHAP explanations.
- Initialized a demonstration retention campaign.
- Implemented public demonstration write restrictions.
- Integrated FastAPI through an embedded ASGI transport.
- Deployed the application on Streamlit Community Cloud.
- Validated the deployed dashboard and inference services.
- Protected database credentials through cloud secrets.

**Live application:**
https://customer-retention-intelligence-app.streamlit.app/

**Deployment decision:** Streamlit Community Cloud
and Neon PostgreSQL were selected to avoid paid hosting
and local virtualization requirements. FastAPI runs
internally within the cloud application and remains
independently runnable during local development.

## Phase 16 — Documentation and Portfolio Preparation

- Finalized the professional GitHub README.
- Documented the end-to-end system architecture.
- Added application screenshots and public demonstration links.
- Completed cloud deployment documentation.
- Created the production model card.
- Documented project limitations and future improvements.
- Prepared CV and portfolio descriptions.
- Prepared technical interview discussion topics.

## Final Project Status

All 16 project development phases have been completed.

The platform integrates machine learning, explainable AI,
database engineering, backend API development, business
intelligence, automated quality assurance and cloud deployment.

**Live demonstration:**
https://customer-retention-intelligence-app.streamlit.app/