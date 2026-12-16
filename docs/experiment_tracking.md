# Experiment Tracking and Model Management

## 1. Overview

Phase 10 introduces an experiment tracking and model management layer to the Customer Retention Intelligence Platform using MLflow.

The objective is to improve experiment reproducibility, model traceability, artifact management, deployment consistency and model governance.

Previously generated machine learning results were integrated into MLflow without repeating model training, hyperparameter optimization or explainability calculations.

## 2. Objectives

- Establish a persistent local experiment tracking server.
- Track model parameters, evaluation metrics and configuration artifacts.
- Integrate historical machine learning experiments.
- Preserve hyperparameter optimization results.
- Track probability calibration and business decision policies.
- Package the production model with its inference logic.
- Register and manage model versions.
- Integrate SHAP explainability artifacts.
- Validate independent model loading.
- Implement controlled model promotion.
- Maintain reproducibility and artifact integrity.

## 3. Technology Stack

| Technology | Purpose |
|---|---|
| MLflow 3.18.1 | Experiment tracking and model management |
| SQLite | Persistent tracking and registry metadata |
| MLflow PyFunc | Custom model packaging and inference |
| Joblib | Original model serialization |
| SHA-256 | Artifact integrity verification |
| Pytest | Automated testing |
| PowerShell | Tracking server startup automation |

## 4. Tracking Architecture

The platform uses a local MLflow tracking server with a SQLite backend and proxied filesystem artifact storage.

```text
Development Notebooks
        |
Reusable Tracking Modules
        |
MLflow Tracking Server
        |
        +-- SQLite Metadata Database
        |
        +-- Artifact Storage
        |
        +-- Model Registry
```

### Tracking Configuration

| Configuration | Value |
|---|---|
| Tracking URI | http://127.0.0.1:5000 |
| Backend database | mlflow_storage/tracking.db |
| Artifact storage | mlflow_storage/artifacts/ |
| Registered model | customer_churn_model |
| Candidate alias | candidate |
| Champion alias | champion |

The server is bound to the local loopback interface for development purposes.

## 5. Experiment Organization

| Experiment | Active Runs |
|---|---:|
| customer-churn-baseline | 9 |
| customer-churn-advanced | 10 |
| customer-churn-optimization | 6 |
| customer-churn-calibration | 15 |
| customer-churn-decision-policy | 36 |
| customer-churn-production | 1 |
| Total | 77 |

A separate smoke-test experiment was used to validate the tracking infrastructure and is excluded from the project experiment count.

## 6. Historical Experiment Integration

Previously generated reports were imported into MLflow to preserve the results of earlier development phases.

The historical integration includes:

- Baseline machine learning experiments.
- Advanced ensemble learning experiments.
- Optimized model configurations.
- Cross-validation and out-of-fold evaluation metrics.
- Probability calibration comparisons.
- Classification threshold evaluation.
- Business decision optimization.
- Final held-out test evaluation.

Historical runs are identified using origin tags to distinguish imported results from newly executed training experiments.

Content-based import identifiers and source file checksums support repeatable imports and duplicate prevention.

Superseded historical runs were archived through controlled reconciliation.

### Hyperparameter Optimization

All 210 previously completed Optuna trials were preserved through an optimization archive artifact.

| Model | Trials |
|---|---:|
| Logistic Regression | 30 |
| Random Forest | 40 |
| Gradient Boosting | 40 |
| XGBoost | 50 |
| LightGBM | 50 |
| Total | 210 |

Hyperparameter optimization was not repeated during experiment tracking integration.

## 7. Production Model Configuration

| Property | Value |
|---|---|
| Model | GradientBoostingClassifier |
| Feature set | Enhanced |
| Raw input features | 19 |
| Transformed features | 56 |
| Calibration method | Sigmoid |
| Calibration folds | 3 |
| Classification threshold | 0.35 |
| Application model version | 1.0.0 |
| Registry version | 1 |
| Random state | 42 |

The original trained model and its metadata remain the authoritative production artifacts.

## 8. Final Held-Out Test Performance

The production model was evaluated on 1,409 previously reserved test records.

| Metric | Value |
|---|---:|
| Accuracy | 0.7715 |
| Balanced accuracy | 0.7556 |
| Precision | 0.5533 |
| Recall | 0.7219 |
| F1-score | 0.6265 |
| ROC AUC | 0.8473 |
| Average precision | 0.6715 |
| Brier score | 0.1346 |
| Log loss | 0.4136 |

Experiment tracking integration did not modify the production model or repeat model selection using the held-out test dataset.

## 9. Custom MLflow Model Packaging

A custom MLflow PyFunc model preserves the existing ChurnPredictor inference behaviour.

The packaged model includes:

- Production model artifact.
- Model metadata.
- Required inference source modules.
- Model input signature.
- Model output signature.
- Synthetic input example.
- Pinned runtime dependencies.

### Model Outputs

| Output | Description |
|---|---|
| churn_probability | Estimated probability of customer churn |
| predicted_churn | Binary churn classification |
| prediction_label | Human-readable prediction |
| classification_threshold | Production classification threshold |
| model_version | Application model version |

The custom packaging approach preserves the production classification threshold of 0.35 instead of relying on the estimator's default classification behaviour.

### Runtime Dependencies

```text
mlflow==3.18.1
cloudpickle==3.1.3
scikit-learn==1.9.1
numpy==2.5.5
pandas==3.1.2
scipy==1.18.1
joblib==1.6.0
optuna==5.1.0
```

## 10. Model Registry

The production model is registered under:

```text
customer_churn_model
```

### Registry Configuration

| Property | Value |
|---|---|
| Registry version | 1 |
| Application version | 1.0.0 |
| Model status | READY |
| Candidate alias | Version 1 |
| Champion alias | Version 1 |
| Promotion status | Approved |

Application model versions and MLflow registry versions are managed as separate identifiers.

### Model Loading

The approved model can be loaded using:

```python
import mlflow

mlflow.set_tracking_uri(
    "http://127.0.0.1:5000"
)

model = mlflow.pyfunc.load_model(
    "models:/customer_churn_model@champion"
)
```

The tracking server must be available when resolving the registered model URI.

## 11. Controlled Model Promotion

The model promotion workflow consists of:

1. Package the validated production model.
2. Register the model version.
3. Assign the candidate alias.
4. Verify prediction parity.
5. Validate explainability artifact integrity.
6. Validate independent environment loading.
7. Obtain explicit promotion approval.
8. Assign the champion alias.
9. Verify champion prediction parity.

Promotion is blocked when required validation conditions are not satisfied.

The promotion function checks the expected registry version, model readiness, validation tags, production run status and associated model checksum.

## 12. Explainability Integration

Seven aggregate explainability artifacts are associated with the production run and registered model version.

```text
explainability/
├── manifest.json
└── reports/
    ├── explainability_metadata.json
    ├── global_shap_importance.csv
    ├── grouped_shap_importance.csv
    ├── builtin_feature_importance.csv
    ├── feature_importance_comparison.csv
    ├── feature_type_summary.csv
    └── feature_group_mapping.csv
```

The explainability manifest records artifact names, file sizes, SHA-256 checksums and the associated production model checksum.

All seven downloaded artifacts passed integrity verification.

Customer-level SHAP reports and explanation background data were not included in this explainability tracking upload.

## 13. Independent Environment Validation

The registered candidate model was downloaded and validated using a separate Python virtual environment outside the original project directory.

The independent environment used the packaged model requirements and Python isolated execution mode.

Three synthetic customer records were used to verify inference consistency.

| Validation | Result |
|---|---|
| Independent model loading | Passed |
| Probability parity | Passed |
| Classification parity | Passed |
| Threshold preservation | Passed |
| Model version preservation | Passed |
| Maximum probability difference | 2.220446049250313e-16 |
| Permitted numerical tolerance | 1e-12 |

The observed probability difference is within the permitted numerical tolerance.

Independent validation evidence was recorded in the production experiment and associated with the registered model version.

## 14. Artifact Integrity

The original production model SHA-256 checksum is:

```text
3b11c94c1f6c541e2ed1cfeb853e1f344995b067ee486f1e3e7c3943fb78dcaa
```

The checksum remained unchanged throughout experiment tracking, model packaging, registration and champion promotion.

The original model, candidate model and champion model produced identical predictions during direct parity validation.

## 15. Automated Testing

The experiment tracking and model management implementation includes automated tests covering:

- Tracking configuration and utilities.
- Historical experiment integration.
- Calibration and decision tracking.
- Model packaging.
- Model registry operations.
- Duplicate registration prevention.
- Explainability manifest generation.
- Artifact integrity validation.
- Candidate alias assignment.
- Controlled champion promotion.
- Invalid promotion rejection.
- SQLite registry integration.


### Known Dependency Warnings

The final regression suite completed successfully with
448 passing tests and four warnings.

| Warning | Count | Origin | Resolution |
|---|---:|---|---|
| SADeprecationWarning | 1 | MLflow SQLAlchemy integration | Monitor future compatibility |
| Integer schema UserWarning | 2 | MLflow schema inference | Retain required integer input validation |
| Pandas4Warning | 1 | MLflow internal DataFrame operations | Monitor future compatibility |

The integer schema warnings relate to required integer
input features, including SeniorCitizen and tenure.

Missing values in these fields are not permitted by the
production inference contract.

The remaining warnings originate from deprecated
operations within third-party library implementations.

No test failures or prediction discrepancies were observed.

Existing dependency versions were retained to preserve
model compatibility and reproducibility.

These warnings should be reviewed during future dependency
upgrades. Required input validation must also be maintained
during backend API development.


### Final Regression Results

| Property | Result |
|---|---|
| Total automated tests passed | 448 |
| Failed tests | 0 |
| Reported warnings | 4 |

A previously identified SQLAlchemy deprecation warning originates from MLflow internals. Dependency warnings should be reviewed before future dependency upgrades.

## 16. Project Components

```text
src/
├── tracking_config.py
├── experiment_tracking.py
├── historical_experiments.py
├── mlflow_model.py
├── model_registry.py
└── explainability_tracking.py

notebooks/
└── 09_experiment_tracking.ipynb

scripts/
├── start_mlflow.ps1
└── validate_packaged_model.py

docs/
└── experiment_tracking.md
```

## 17. Starting the Tracking Server

From the project root, execute:

```powershell
.\scripts\start_mlflow.ps1
```

Open the MLflow interface:

```text
http://127.0.0.1:5000
```

The startup script resolves the project directory, virtual environment, SQLite database and artifact storage paths.

It prevents normal startup against a missing tracking database to reduce the risk of accidentally creating an empty tracking environment.

For a fresh installation, the tracking storage must first be initialized and the experiment records reconstructed or restored.

## 18. Reproducibility and Storage Management

The MLflow database and artifact storage are excluded from Git version control.

The repository maintains the source code, notebooks, configurations, documentation and relevant reproducibility resources.

The local MLflow database and artifact directory must be backed up together to preserve the existing registry and experiment history.

A fresh repository clone does not automatically contain the existing registered model aliases or historical tracking database.

## 19. Limitations

- The tracking server is designed for local development rather than distributed production deployment.
- SQLite is suitable for the current single-user workflow but may require replacement for concurrent production workloads.
- Independent validation covers three synthetic customers on Windows.
- Artifact checksums verify integrity but do not independently establish artifact authenticity or provenance.
- SHAP explanations describe model behaviour and do not establish causal relationships.
- Business retention savings are simulated estimates based on defined assumptions.
- Historical experiment imports preserve previously recorded results rather than recreating original training executions.
- Model promotion is not transactional across concurrent administrators.
- Champion registration does not constitute live API deployment.
- Model and serialized artifact loading must be restricted to trusted sources.

## 20. Conclusion

Phase 10 establishes a reproducible experiment tracking and model management foundation for the Customer Retention Intelligence Platform.

The optimized and calibrated Gradient Boosting model has been packaged, registered, independently validated and approved as the champion model.

The implementation preserves the original production model, classification threshold, evaluation results and explainability associations.

This provides the foundation for subsequent database integration, backend API development, dashboard development and deployment automation.