# Customer Retention Intelligence Platform

An end-to-end Data Science and Machine Learning platform designed to predict customer churn, explain model predictions, identify high-risk customers and support business retention decisions.

## Project Overview

Customer churn is a significant challenge for subscription-based businesses. Identifying customers who are likely to leave can help organizations prioritize retention efforts and make informed business decisions.

This project aims to develop a complete customer retention intelligence platform using machine learning, explainable AI, database integration, backend APIs and interactive data visualization.

## Project Objectives

- Understand customer behaviour and churn patterns.
- Develop reproducible data preprocessing and feature engineering pipelines.
- Train and evaluate multiple machine learning classification models.
- Identify customers with elevated churn risk.
- Explain model predictions using explainable AI techniques.
- Support business retention decisions.
- Develop a prediction API and interactive dashboard.
- Implement automated testing and deployment workflows.

## Dataset

The project uses the IBM Telco Customer Churn sample dataset.

| Property | Description |
|---|---|
| Domain | Telecommunications |
| Customer records | 7,043 |
| Columns | 21 |
| Target variable | Churn |
| Problem type | Binary classification |
| Churned customers | 1,869 |
| Non-churned customers | 5,174 |
| Churn rate | 26.54% |

Dataset source: https://www.kaggle.com/datasets/blastchar/telco-customer-churn

The dataset is excluded from version control. Refer to `data/raw/README.md` for acquisition instructions.

## Technologies

### Currently Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook
- Git

### Planned Technologies

- XGBoost and LightGBM
- Optuna
- SHAP
- MLflow
- PostgreSQL
- FastAPI
- Streamlit
- Pytest
- Docker
- GitHub Actions

## Getting Started

### Prerequisites

- Python 3.12
- Git
- Visual Studio Code
- Python and Jupyter extensions for Visual Studio Code

### Environment Setup

Create a Python virtual environment:

```powershell
python -m venv .venv
```

Activate the virtual environment on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install project dependencies:

```powershell
pip install -r requirements.txt
```

Verify dependency compatibility:

```powershell
pip check
```

Download the dataset according to the instructions in `data/raw/README.md`.

## Current Project Status

Under active development.

- Business problem definition and project planning completed.
- Development environment configured.
- Git repository initialized.
- Dataset acquired and initially verified.
- Data understanding notebook created.

## Limitations

The project uses a static sample dataset. Model predictions and retention recommendations will be developed for demonstration and educational purposes. They do not establish causal relationships or guarantee real-world retention outcomes.

## Author

Anjana Kuruppuarachchi

BSc (Hons) Information Technology — Data Science Specialization

Sri Lanka Institute of Information Technology (SLIIT)