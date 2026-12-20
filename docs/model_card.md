
# Model Card — Customer Churn Prediction

## Model Identification

| Property | Value |
|---|---|
| Model | Gradient Boosting Classifier |
| Model version | 1.0.0 |
| Framework | Scikit-learn |
| Feature set | Enhanced |
| Calibration | Sigmoid |
| Classification threshold | 0.35 |
| Random seed | 42 |

## Intended Use

The model estimates customer churn probabilities using telecommunications customer profile, subscription, contract, tenure and billing information.

Its intended use is customer risk assessment and decision support for retention planning.

The model should not independently determine consequential customer treatment without appropriate business review.

## Training and Evaluation

The original IBM Telco Customer Churn dataset contains 7,043 customer records.

A stratified 80/20 split produced 5,634 training records and 1,409 held-out test records.

Model selection, preprocessing, optimization and threshold selection were conducted using the development partition.

The held-out partition was reserved for final evaluation.

## Hyperparameters

| Parameter | Value |
|---|---:|
| n_estimators | 350 |
| learning_rate | 0.1019252289 |
| max_depth | 1 |
| min_samples_leaf | 10 |
| min_samples_split | 7 |
| subsample | 0.9795894522 |

## Held-Out Performance

| Metric | Result |
|---|---:|
| Accuracy | 0.7715 |
| Balanced Accuracy | 0.7556 |
| Precision | 0.5533 |
| Recall | 0.7219 |
| F1 Score | 0.6265 |
| ROC-AUC | 0.8473 |
| Average Precision | 0.6715 |
| Brier Score | 0.1346 |
| Log Loss | 0.4136 |

## Explainability

The deployed model uses tree-path-dependent SHAP, explanation version 1.1.0.

The explanation service aggregates transformed feature contributions into 26 original and engineered features.

Contributions are reported in calibrated log-odds units.

## Model Integrity

The model artifact is versioned and checked against a recorded SHA-256 checksum.

Inference also validates feature schemas and compatible dependency versions.

## Limitations

- The training dataset represents a static telecom customer population.
- Performance on new organizations and time periods has not been established.
- Synthetic demonstration data is not evidence of real-world generalization.
- Churn probabilities are statistical estimates.
- SHAP explanations do not establish causation.
- Retention recommendations are not experimentally validated interventions.
- Subgroup fairness and production data drift require further evaluation.

## Monitoring Recommendations

A future production deployment should monitor:

- Input schema and feature distributions
- Prediction probability distributions
- Data and concept drift
- Churn prevalence and classification performance
- Probability calibration
- Subgroup performance
- Intervention outcomes and model effectiveness

Retraining and deployment should require independent validation and version-controlled model promotion.
