# Phase 08 — Model Optimization and Final Evaluation

## 1. Objective

Optimize candidate machine learning models, improve probability reliability, determine appropriate classification thresholds, evaluate business retention strategies, and prepare a reproducible production inference pipeline.

## 2. Hyperparameter Optimization

Optuna was used to optimize five machine learning model families using the Tree-structured Parzen Estimator (TPE) sampler.

### Optimization Configuration

- Optimization direction: Maximize
- Primary metric: Average Precision
- Cross-validation: Stratified 5-fold
- Random state: 42
- Feature sets: Baseline and Enhanced
- Persistent study storage: SQLite
- Total completed trials: 210
- Cross-validation fits during optimization: 1,050

### Optimization Results

| Model | Trials | Previous AP | Optimized AP | Relative Improvement |
|---|---:|---:|---:|---:|
| XGBoost | 50 | 0.6689 | 0.6732 | 0.64% |
| LightGBM | 50 | 0.6683 | 0.6729 | 0.69% |
| Gradient Boosting | 40 | 0.6691 | 0.6707 | 0.24% |
| Random Forest | 40 | 0.6208 | 0.6696 | 7.86% |
| Logistic Regression | 30 | 0.6620 | 0.6634 | 0.22% |

Random Forest achieved the largest relative improvement following hyperparameter optimization.

XGBoost achieved the highest optimized cross-validation Average Precision.

All five optimized model scores were successfully reproduced.

## 3. Overfitting Analysis

| Model | Training AP | Validation AP | AP Gap |
|---|---:|---:|---:|
| XGBoost | 0.7142 | 0.6732 | 0.0410 |
| LightGBM | 0.7327 | 0.6729 | 0.0598 |
| Gradient Boosting | 0.6927 | 0.6707 | 0.0220 |
| Random Forest | 0.7505 | 0.6696 | 0.0810 |
| Logistic Regression | 0.6703 | 0.6634 | 0.0069 |

Hyperparameter optimization substantially reduced Random Forest overfitting.

Gradient Boosting demonstrated competitive predictive performance with a relatively small training-validation performance gap.

## 4. Probability Calibration

Three probability calibration approaches were evaluated for each optimized model:

- Uncalibrated probabilities
- Sigmoid calibration
- Isotonic calibration

Calibration performance was assessed using Brier score, log loss, ROC AUC and Average Precision.

### Selected Calibration Methods

| Model | Calibration Method | Brier Score | Log Loss |
|---|---|---:|---:|
| Gradient Boosting | Sigmoid | 0.1329 | 0.4104 |
| LightGBM | Sigmoid | 0.1331 | 0.4105 |
| XGBoost | Uncalibrated | 0.1332 | 0.4108 |
| Random Forest | Uncalibrated | 0.1341 | 0.4132 |
| Logistic Regression | Sigmoid | 0.1342 | 0.4143 |

Gradient Boosting achieved the lowest reported Brier score and log loss among the evaluated configurations.

## 5. Classification Threshold Optimization

Classification thresholds were evaluated using development out-of-fold predictions.

The evaluated strategies included:

- Default classification threshold
- Maximum F1-score
- Maximum balanced accuracy
- Maximum estimated net savings
- Capacity-constrained campaign selection

A production classification threshold of 0.35 was selected for the calibrated Gradient Boosting model.

Classification thresholds and campaign capacity limits are treated as separate decision mechanisms.

## 6. Business Decision Optimization

Customer retention strategies were evaluated using the following illustrative business assumptions:

| Parameter | Value |
|---|---:|
| Customer retention value | $300 |
| Customer contact cost | $10 |
| Retention intervention success rate | 30% |
| Default campaign capacity | 30% |

The analysis included:

- Estimated retained customers
- Campaign costs
- Estimated net savings
- Return on investment
- Capacity-constrained customer prioritization
- Business assumption sensitivity analysis

Customers are prioritized according to their predicted churn probabilities.

The financial results represent simulated outcomes under assumed business conditions rather than realized financial savings.

## 7. Final Model Selection

Gradient Boosting was selected as the production model based on a combination of predictive performance, probability reliability, generalization characteristics and business decision performance.

Although Random Forest achieved slightly higher simulated savings at 30% development campaign capacity, Gradient Boosting provided a smaller training-validation performance gap and better probability evaluation metrics.

### Production Configuration

| Parameter | Value |
|---|---|
| Model | Gradient Boosting |
| Feature set | Enhanced |
| Calibration method | Sigmoid |
| Classification threshold | 0.35 |
| Default campaign capacity | 30% |
| Model version | 1.0.0 |
| Raw input features | 19 |
| Training customers | 5,634 |
| Held-out test customers | 1,409 |

The production configuration was frozen before held-out test evaluation.

## 8. Final Held-Out Test Evaluation

| Metric | Default Threshold (0.50) | Production Threshold (0.35) |
|---|---:|---:|
| Accuracy | 0.8055 | 0.7715 |
| Balanced Accuracy | 0.7157 | 0.7556 |
| Precision | 0.6712 | 0.5533 |
| Recall | 0.5241 | 0.7219 |
| Specificity | 0.9072 | 0.7894 |
| F1-score | 0.5886 | 0.6265 |
| ROC AUC | 0.8473 | 0.8473 |
| Average Precision | 0.6715 | 0.6715 |

### Production Confusion Matrix

| Actual / Predicted | No Churn | Churn |
|---|---:|---:|
| No Churn | 817 | 218 |
| Churn | 104 | 270 |

The production threshold identified 74 additional churn customers compared with the default threshold.

False negatives decreased from 178 to 104, representing a 41.57% reduction in missed churn customers.

### Probability Evaluation

| Metric | Development OOF | Held-Out Test |
|---|---:|---:|
| Brier Score | 0.1329 | 0.1346 |
| Log Loss | 0.4104 | 0.4136 |
| ROC AUC | 0.8502 | 0.8473 |
| Average Precision | 0.6689 | 0.6715 |

The held-out evaluation demonstrated comparable performance to the development results.

## 9. Held-Out Business Evaluation

| Strategy | Customers Flagged | Churners Identified | Estimated Net Savings | Simulated ROI |
|---|---:|---:|---:|---:|
| Default threshold | 292 | 196 | $14,720 | 504.11% |
| Production threshold | 488 | 270 | $19,420 | 397.95% |
| Capacity prioritization | 422 | 249 | $18,190 | 431.04% |

The capacity-constrained strategy respected the 30% campaign capacity while achieving approximately 23.57% higher estimated net savings than the default threshold strategy.

## 10. Model Serialization and Production Inference

The fitted preprocessing, classification and calibration components were serialized using Joblib.

### Production Artifacts

- `models/churn_model.joblib`
- `models/model_metadata.json`
- `reports/final/frozen_model_configuration.json`

### Production Inference Service

The `ChurnPredictor` class was implemented in `src/prediction.py`.

Supported functionality includes:

- Model loading and fitted-state validation
- Metadata validation
- SHA-256 artifact integrity verification
- Software dependency version validation
- Raw feature schema validation
- Single-customer prediction
- Batch customer prediction
- Calibrated churn probability generation
- Production threshold application
- Model version tracking
- JSON-compatible prediction outputs

Serialized model predictions were successfully reproduced for all 1,409 held-out customers with a maximum probability difference of 0.0.

## 11. Automated Testing

| Development Stage | Cumulative Tests Passed |
|---|---:|
| Baseline model development | 101 |
| Advanced model development | 148 |
| Hyperparameter optimization | 178 |
| Calibration and decision optimization | 212 |
| Production inference | 245 |

All 245 automated tests passed.

Dependency verification reported no broken requirements.

## 12. Generated Reports

Optimization and decision analysis reports are stored in:

`reports/optimization/`

Final evaluation reports are stored in:

`reports/final/`

The generated reports include optimization trial results, model comparisons, hyperparameter importance, calibration metrics, threshold analysis, capacity analysis, sensitivity analysis, final test predictions and business evaluation results.

## 13. Limitations

- The dataset represents a single historical telecommunications customer population.
- Hyperparameter, calibration and threshold selection reused development data, so development performance estimates may contain selection optimism.
- The held-out dataset provides an independent final evaluation but does not establish temporal or cross-company generalization.
- Business assumptions are illustrative and require validation using real operational data.
- Churn probability does not directly estimate the causal effectiveness of retention interventions.
- The production classification threshold does not automatically enforce campaign capacity.
- Serialized model artifacts require compatible software dependencies and trusted artifact sources.

## 14. Completion Status

The trained production model is ready for explainability development and subsequent application integration.