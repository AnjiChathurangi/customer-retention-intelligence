# Customer Retention Intelligence Platform — Project Plan

## Project Objective

Develop a reproducible, end-to-end customer retention intelligence platform that combines customer churn prediction, explainable machine learning and business decision support.

## Development Roadmap

| Phase | Development Stage | Status |
|---|---|---|
| 01 | Business Problem and Project Planning | Completed |
| 02 | Environment Setup and Data Acquisition | Completed |
| 03 | Data Understanding and Quality Assessment | Pending |
| 04 | Exploratory Data Analysis | Pending |
| 05 | Preprocessing and Feature Engineering | Pending |
| 06 | Baseline Machine Learning Models | Pending |
| 07 | Advanced Machine Learning Models | Pending |
| 08 | Model Optimization and Final Evaluation | Pending |
| 09 | Explainable AI | Pending |
| 10 | Experiment Tracking and Model Management | Pending |
| 11 | Database Design and Integration | Pending |
| 12 | Backend API Development | Pending |
| 13 | Interactive Dashboard Development | Pending |
| 14 | Software Testing and Quality Assurance | Pending |
| 15 | Containerization and CI/CD | Pending |
| 16 | Documentation and Portfolio Preparation | Pending |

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


