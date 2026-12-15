# Phase 09 — Explainable AI

## 1. Objective

Develop a reproducible explainable machine learning framework that provides global model interpretation, individual customer explanations and business-oriented retention insights for the production churn prediction model.

## 2. Production Model Configuration

| Parameter | Configuration |
|---|---|
| Model | Optimized Gradient Boosting |
| Model version | 1.0.0 |
| Feature configuration | Enhanced |
| Probability calibration | Sigmoid |
| Classification threshold | 0.35 |
| Raw input features | 19 |
| Engineered features | 7 |
| Transformed features | 56 |
| SHAP version | 0.54.1 |
| Random state | 42 |

## 3. Explainability Architecture

The explainability framework reuses the trained production model and its fitted preprocessing pipeline without retraining or modifying model parameters.

The framework consists of:

- Extraction of the fitted Gradient Boosting classifier.
- Reuse of the production preprocessing pipeline.
- SHAP background dataset preparation.
- Global feature importance analysis.
- Feature dependence analysis.
- Individual customer explanations.
- Calibrated log-odds explanations.
- Probability-space explanations.
- Business-friendly explanation generation.
- Reusable production explanation service.

## 4. Explanation Datasets

| Dataset | Customers | Transformed features |
|---|---:|---:|
| Background dataset | 100 | 56 |
| Global explanation dataset | 500 | 56 |
| Local explanation dataset | 10 | 56 |
| Probability-space demonstration | 3 | 56 |

Explanation datasets were derived from the training partition. The held-out test dataset was not used to modify the production model or its explanation configuration.

## 5. Global Feature Importance

Global feature importance was calculated using mean absolute SHAP contributions.

### Top Original and Engineered Feature Groups

| Rank | Feature | Mean Absolute SHAP | Importance |
|---:|---|---:|---:|
| 1 | Contract | 0.5617 | 17.88% |
| 2 | tenure | 0.5300 | 16.87% |
| 3 | InternetService | 0.3625 | 11.53% |
| 4 | OnlineSecurity | 0.2114 | 6.73% |
| 5 | PaymentMethod | 0.1673 | 5.32% |
| 6 | TotalCharges | 0.1644 | 5.23% |
| 7 | TechSupport | 0.1605 | 5.11% |
| 8 | PaperlessBilling | 0.1564 | 4.98% |
| 9 | MultipleLines | 0.1539 | 4.90% |
| 10 | MonthlyCharges | 0.1270 | 4.04% |

Contract type, customer tenure and internet service collectively account for approximately 46.28% of grouped SHAP importance.

### Original and Engineered Feature Contributions

| Feature Type | Feature Count | Relative Importance |
|---|---:|---:|
| Original | 19 | 93.37% |
| Engineered | 7 | 6.63% |

ChargeDifference and AverageMonthlySpend were the engineered features with nonzero SHAP importance.

The Spearman rank correlation between transformed-feature SHAP importance and built-in Gradient Boosting feature importance was approximately 0.996.

## 6. Feature Dependence Analysis

### Customer Tenure

| Tenure Group | Customers | Mean Predicted Churn Probability |
|---|---:|---:|
| 0–6 months | 106 | 52.90% |
| 7–12 months | 48 | 39.82% |
| 13–24 months | 84 | 25.19% |
| 25–48 months | 104 | 21.85% |
| 49+ months | 158 | 8.91% |

### Contract Type

| Contract | Mean Predicted Churn Probability |
|---|---:|
| Month-to-month | 42.58% |
| One year | 10.41% |
| Two year | 3.76% |

### Key Findings

- Shorter customer tenure was associated with higher predicted churn risk.
- Month-to-month contracts contributed positively to predicted churn risk.
- Longer-term contracts generally contributed negatively to predicted churn risk.
- Fiber optic internet service was associated with higher predicted risk.
- Customers without online security or technical support generally received higher risk predictions.
- Electronic check payments were associated with higher predicted churn risk.

These findings describe model behaviour and associations within the explanation sample rather than established causal relationships.

## 7. Individual Customer Explanations

Three representative customer cases were examined.

| Customer Index | Actual Churn | Predicted Probability | Predicted Churn |
|---|---:|---:|---:|
| 742 | 1 | 90.15% | 1 |
| 2110 | 0 | 0.52% | 0 |
| 2801 | 0 | 86.59% | 1 |

The examples demonstrate high-risk predictions, low-risk predictions and false-positive predictions within the training explanation sample.

Individual explanations include:

- SHAP waterfall plots.
- Risk-increasing contributions.
- Risk-decreasing contributions.
- Grouped feature contributions.
- Customer feature values.
- Calibrated probability reconstruction.

## 8. Explanation Output Spaces

Three explanation approaches were implemented.

| Approach | Reference Value | Purpose |
|---|---:|---|
| Raw Tree SHAP | -1.339502 | Raw model score interpretation |
| Calibrated Tree SHAP | -1.333287 | Production calibrated log-odds interpretation |
| Probability-space SHAP | 0.288155 | Probability-based business interpretation |

The production explanation service uses calibrated log-odds contributions.

Probability-space SHAP provides additive probability contributions that can be expressed in percentage points.

The probability obtained by transforming the reference log-odds is approximately 20.86%, whereas the mean background probability is approximately 28.82%. These values differ because the sigmoid transformation is nonlinear.

## 9. Business Explanation Framework

Technical feature names and contributions are converted into business-friendly explanations containing:

- Feature name.
- Human-readable display name.
- Customer feature value.
- Signed contribution.
- Contribution direction.
- Suggested retention action.
- Contribution unit.

Suggested retention actions include:

- Reviewing customer onboarding and engagement.
- Evaluating suitable contract options and incentives.
- Reviewing internet service quality.
- Reviewing payment experience.
- Evaluating online security and technical support requirements.

Demographic attributes are excluded from direct retention action recommendations.

Suggested actions are decision-support recommendations and are not proven causal interventions.

## 10. Production Explanation Service

The reusable ChurnExplainer service supports:

- Single-customer explanations.
- Batch customer explanations.
- Production prediction consistency.
- Grouped feature contributions.
- Calibrated probability reconstruction.
- Configurable numbers of displayed risk factors.
- JSON-compatible outputs.
- Input schema validation.
- Background artifact integrity validation.
- Model and background compatibility validation.
- Feature column order independence.

### Performance

| Metric | Observed Result |
|---|---:|
| Explainer initialization | 0.0408 seconds |
| Customers explained | 10 |
| Batch execution time | 0.1051 seconds |
| Average time per customer | 0.010511 seconds |

These measurements represent local execution performance and are not production API latency benchmarks.

## 11. Mathematical Validation

| Validation | Maximum Absolute Error |
|---|---:|
| Global raw SHAP reconstruction | 2.44 × 10⁻⁸ |
| Local raw SHAP reconstruction | 9.48 × 10⁻⁹ |
| Grouped SHAP additivity | 8.88 × 10⁻¹⁶ |
| Global calibrated probability reconstruction | 4.45 × 10⁻⁹ |
| Local calibrated probability reconstruction | 8.33 × 10⁻¹⁰ |
| Probability-space SHAP reconstruction | 1.22 × 10⁻¹⁵ |
| Production explanation reconstruction | 8.33 × 10⁻¹⁰ |

All explanation reconstruction and consistency checks passed.

## 12. Automated Testing

| Test Category | Tests |
|---|---:|
| Existing project tests | 245 |
| Business explanation tests | 34 |
| Production explanation service tests | 38 |
| Mathematical explanation tests | 9 |
| Total | 326 |

Automated tests cover mathematical consistency, business explanation formatting, artifact validation, prediction consistency, invalid inputs and JSON serialization.

## 13. Implementation Files

- `src/model_explainability.py`
- `src/business_explanations.py`
- `src/explanation_service.py`
- `src/model_config.py`
- `notebooks/08_model_explainability.ipynb`
- `tests/test_model_explainability.py`
- `tests/test_business_explanations.py`
- `tests/test_explanation_service.py`

## 14. Production Artifacts

- `models/churn_model.joblib`
- `models/model_metadata.json`
- `models/explanation_background.csv`
- `models/explanation_background.json`

The explanation background contains 100 transformed customer feature records and is associated with the production model through metadata and integrity checks.

## 15. Limitations

- SHAP explains model predictions rather than causal relationships.
- Explanation results depend on the selected background dataset.
- Correlated and engineered features may share predictive contributions.
- Probability-space SHAP was demonstrated on a limited customer sample.
- The production explanation service is specific to the selected sigmoid-calibrated Gradient Boosting architecture.
- High predicted risk does not guarantee that a customer will churn.
- Excluding demographic attributes from retention recommendations does not establish model fairness.
- Artifact-dependent tests require compatible model and background artifacts.
- Artifact checksums verify integrity but do not establish authenticity.
- Retention recommendations require further business validation.

## 16. Conclusion

Phase 09 successfully established an explainable machine learning framework that connects production churn predictions with global feature importance, individual customer explanations and actionable business insights.

The production explanation service is ready for integration with the planned backend API and interactive customer retention dashboard.