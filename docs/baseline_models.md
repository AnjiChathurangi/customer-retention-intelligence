# Baseline Machine Learning Models

## 1. Overview

This development phase establishes a reproducible baseline classification framework for customer churn prediction. Multiple algorithms, feature configurations and class imbalance strategies are evaluated before advanced model development.

## 2. Training Dataset

| Property | Value |
|---|---|
| Training records | 5,634 |
| Reserved test records | 1,409 |
| Raw predictor features | 19 |
| Engineered features | 7 |
| Non-churn customers | 4,139 |
| Churn customers | 1,495 |
| Churn prevalence | 26.54% |
| Target encoding | No = 0, Yes = 1 |

Customer identifiers and target values are excluded from predictor features.

## 3. Evaluation Methodology

- Five-fold stratified cross-validation
- Random state of 42
- Identical validation folds across configurations
- Fold-specific preprocessing and model fitting
- Average Precision as the primary selection metric
- Default classification threshold of 0.5
- Out-of-fold predictions for customer-level evaluation
- Reserved test dataset excluded from model development

## 4. Baseline Algorithms

| Algorithm | Purpose |
|---|---|
| DummyClassifier | Minimum performance benchmark |
| Logistic Regression | Interpretable statistical classification baseline |
| Decision Tree | Nonlinear classification baseline |

## 5. Experimental Configurations

Two feature sets and two class weighting strategies were evaluated for Logistic Regression and Decision Tree. DummyClassifier was evaluated using the baseline feature set without class weighting.

A total of nine configurations and 45 cross-validation fold results were generated.

## 6. Model Comparison

| Rank | Algorithm | Features | Weighting | Mean AP | ROC-AUC |
|---|---|---|---|---:|---:|
| 1 | Logistic Regression | Enhanced | None | 0.6620 | 0.8471 |
| 2 | Logistic Regression | Baseline | None | 0.6615 | 0.8462 |
| 3 | Logistic Regression | Enhanced | Balanced | 0.6608 | 0.8470 |
| 4 | Logistic Regression | Baseline | Balanced | 0.6599 | 0.8460 |
| 5 | Decision Tree | Baseline | Balanced | 0.3910 | 0.6646 |
| 6 | Decision Tree | Enhanced | None | 0.3814 | 0.6592 |
| 7 | Decision Tree | Enhanced | Balanced | 0.3729 | 0.6490 |
| 8 | Decision Tree | Baseline | None | 0.3699 | 0.6470 |
| 9 | DummyClassifier | Baseline | None | 0.2654 | 0.5000 |

## 7. Leading Baseline Configuration

| Metric | Mean CV Score |
|---|---:|
| Accuracy | 0.8081 |
| Balanced Accuracy | 0.7207 |
| Precision | 0.6750 |
| Recall | 0.5344 |
| Specificity | 0.9070 |
| F1-score | 0.5960 |
| ROC-AUC | 0.8471 |
| Average Precision | 0.6620 |
| Average Precision Standard Deviation | 0.0158 |

The enhanced Logistic Regression configuration without class weighting achieved the highest mean validation Average Precision.

## 8. Feature Engineering Findings

Enhanced features improved unweighted Logistic Regression Average Precision from 0.6615 to 0.6620.

However, the improvement was marginal, and only two out of five validation folds improved. Therefore, there is insufficient evidence to establish a meaningful predictive advantage.

Both feature sets are retained for advanced model development.

## 9. Class Imbalance Findings

Balanced class weighting increased baseline Logistic Regression recall from 0.5438 to 0.8013 while reducing precision from 0.6538 to 0.5167.

Average Precision and ROC-AUC remained relatively stable.

This demonstrates the importance of evaluating classification thresholds and business intervention costs.

## 10. Generalization Analysis

Logistic Regression configurations demonstrated relatively small training-validation performance gaps.

Unrestricted Decision Trees achieved training Average Precision of 1.0000 but validation Average Precision below 0.4000, indicating substantial overfitting.

Tree complexity optimization is deferred to the model optimization phase.

## 11. Out-of-Fold Evaluation

Five representative configurations were evaluated using out-of-fold predictions covering all 5,634 training customers.

| Configuration | TN | FP | FN | TP |
|---|---:|---:|---:|---:|
| DummyClassifier | 4139 | 0 | 1495 | 0 |
| Logistic Regression — Baseline | 3708 | 431 | 682 | 813 |
| Logistic Regression — Enhanced | 3754 | 385 | 696 | 799 |
| Logistic Regression — Balanced | 3018 | 1121 | 297 | 1198 |
| Decision Tree — Balanced | 3435 | 704 | 749 | 746 |

Pooled out-of-fold metrics are used for customer-level analysis, while mean cross-validation metrics remain the primary model selection criterion.

## 12. Customer Segment Error Analysis

The leading baseline model exhibited the following false-negative rates at the default classification threshold:

| Contract Type | Actual Churners | Missed Churners | False-Negative Rate |
|---|---:|---:|---:|
| Month-to-month | 1326 | 527 | 39.74% |
| One year | 130 | 130 | 100.00% |
| Two year | 39 | 39 | 100.00% |

These findings identify a limitation requiring further investigation during advanced model evaluation and threshold optimization.

## 13. Preliminary Risk Segmentation

| Risk Level | Customers | Actual Churners | Observed Churn Rate |
|---|---:|---:|---:|
| Low | 3273 | 284 | 8.68% |
| Medium | 1177 | 412 | 35.00% |
| High | 867 | 539 | 62.17% |
| Critical | 317 | 260 | 82.02% |

The high and critical risk groups represent approximately 21.02% of training customers and contain 799 actual churners.

These risk categories are exploratory and have not been validated as production decision thresholds.

## 14. Software Implementation

| File | Responsibility |
|---|---|
| `src/model_config.py` | Model configuration and report paths |
| `src/model_training.py` | Training data preparation and baseline pipeline construction |
| `src/model_evaluation.py` | Classification metrics, cross-validation and OOF prediction generation |
| `notebooks/04_baseline_models.ipynb` | Baseline experiments and business error analysis |
| `tests/test_model_training.py` | Automated training component tests |
| `tests/test_model_evaluation.py` | Automated evaluation component tests |

## 15. Experiment Reports

Aggregate experimental results are stored in `reports/baseline/`.

- `cv_fold_results.csv`
- `cv_summary.csv`
- `model_leaderboard.csv`
- `feature_impact.csv`
- `class_weighting_impact.csv`
- `paired_feature_comparison.csv`
- `generalization_results.csv`
- `oof_metrics.csv`
- `confusion_summary.csv`
- `risk_summary.csv`
- `contract_error_analysis.csv`
- `internet_error_analysis.csv`
- `payment_error_analysis.csv`

Customer-level prediction reports are not exported to the repository.

## 16. Validation

- Training data integrity verification
- Baseline experiment integrity verification
- Class weighting and feature comparison verification
- All 14 out-of-fold integrity checks passed
- All 13 aggregate experiment reports exported and verified
- Automated Pytest tests implemented for training and evaluation components

## 17. Limitations and Next Steps

Baseline model selection remains provisional. Hyperparameter optimization, probability calibration, threshold optimization and final held-out test evaluation are pending.

The next development phase evaluates Random Forest, XGBoost and LightGBM using the established preprocessing and evaluation framework.