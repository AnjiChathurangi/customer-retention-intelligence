# Advanced Machine Learning Models

## Overview

This phase extends the Customer Retention Intelligence Platform with ensemble learning algorithms to investigate nonlinear customer churn patterns, feature interactions and predictive performance improvements.

All advanced models reuse the existing preprocessing, feature engineering, model training and evaluation framework.

## Evaluation Strategy

- Training partition: 5,634 customers
- Reserved test partition: 1,409 customers
- Stratified five-fold cross-validation
- Random state: 42
- Primary selection metric: Average Precision
- Classification threshold: 0.5
- Fold-specific preprocessing and model fitting
- Out-of-fold probability and classification evaluation

The held-out test dataset remains reserved for final evaluation.

## Random Forest

### Experiment Configurations

| Configuration | Feature Set | Class Weight |
|---|---|---|
| Random Forest - Baseline | Baseline | None |
| Random Forest - Balanced | Baseline | Balanced |
| Random Forest - Enhanced | Enhanced | None |

### Initial Hyperparameters

| Parameter | Value |
|---|---|
| n_estimators | 200 |
| criterion | gini |
| max_depth | None |
| min_samples_split | 2 |
| min_samples_leaf | 1 |
| max_features | sqrt |
| bootstrap | True |
| random_state | 42 |
| n_jobs | 1 |

Numerical scaling is disabled because Random Forest uses tree-based feature splitting.

### Cross-Validation Results

| Configuration | Accuracy | Recall | F1 | ROC AUC | Average Precision |
|---|---:|---:|---:|---:|---:|
| Random Forest - Enhanced | 0.7909 | 0.4870 | 0.5528 | 0.8254 | 0.6208 |
| Random Forest - Baseline | 0.7861 | 0.4809 | 0.5439 | 0.8212 | 0.6145 |
| Random Forest - Balanced | 0.7733 | 0.6408 | 0.5997 | 0.8228 | 0.6052 |

### Out-of-Fold Results

| Configuration | Accuracy | Precision | Recall | F1 | ROC AUC | Average Precision |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest - Enhanced | 0.7911 | 0.6375 | 0.4930 | 0.5560 | 0.8253 | 0.6189 |
| Random Forest - Baseline | 0.7867 | 0.6253 | 0.4890 | 0.5488 | 0.8210 | 0.6122 |
| Random Forest - Balanced | 0.7725 | 0.5617 | 0.6482 | 0.6019 | 0.8225 | 0.6023 |

### Generalization Analysis

| Configuration | Training AP | Validation AP | Generalization Gap |
|---|---:|---:|---:|
| Random Forest - Enhanced | 0.9999 | 0.6208 | 0.3791 |
| Random Forest - Baseline | 0.9998 | 0.6145 | 0.3854 |
| Random Forest - Balanced | 0.9999 | 0.6052 | 0.3947 |

All initial Random Forest configurations demonstrate substantial overfitting. Unrestricted tree depth and small minimum leaf sizes are likely contributing factors.

Hyperparameter optimization and regularization will be investigated during Phase 08.

### Key Findings

- The enhanced configuration achieved the highest mean validation Average Precision among Random Forest configurations.
- Class weighting improved OOF recall from 0.4890 to 0.6482 while reducing precision and Average Precision.
- Feature engineering produced modest improvements across all reported OOF metrics.
- The initial Random Forest configurations did not outperform the enhanced Logistic Regression model in OOF Average Precision.
- Additional model complexity does not guarantee improved generalization.
- Observed differences between Random Forest configurations are preliminary and do not establish statistical significance.

### Experiment Reports

Reports are stored in `reports/advanced/`.

- `random_forest_cv_results.csv`
- `random_forest_cv_summary.csv`
- `random_forest_oof_metrics.csv`
- `random_forest_oof_predictions.csv`

### Automated Testing

Sixteen additional automated tests were implemented to verify Random Forest registration, configuration, class weighting, pipeline construction, estimator cloning, fitting, prediction probabilities and reproducibility.

All 117 project tests passed.


## Gradient Boosting

Gradient Boosting was implemented using Scikit-learn's `GradientBoostingClassifier`. The algorithm sequentially constructs shallow decision trees to minimize binary classification log-loss.

### Experiment Configurations

| Configuration | Feature Set | Imbalance Strategy |
|---|---|---|
| Gradient Boosting - Baseline | Baseline | None |
| Gradient Boosting - Enhanced | Enhanced | None |

### Initial Hyperparameters

| Parameter | Value |
|---|---|
| loss | log_loss |
| n_estimators | 200 |
| learning_rate | 0.05 |
| max_depth | 3 |
| subsample | 1.0 |
| min_samples_split | 2 |
| min_samples_leaf | 1 |
| random_state | 42 |

Numerical scaling is disabled. Class weighting and hyperparameter optimization are deferred to Phase 08.

### Cross-Validation Results

| Configuration | Accuracy | Precision | Recall | F1 | ROC AUC | Average Precision |
|---|---:|---:|---:|---:|---:|---:|
| Gradient Boosting - Baseline | 0.8021 | 0.6589 | 0.5278 | 0.5858 | 0.8478 | 0.6691 |
| Gradient Boosting - Enhanced | 0.8028 | 0.6638 | 0.5231 | 0.5846 | 0.8470 | 0.6641 |

### Out-of-Fold Results

| Configuration | Accuracy | Precision | Recall | F1 | ROC AUC | Average Precision |
|---|---:|---:|---:|---:|---:|---:|
| Gradient Boosting - Baseline | 0.8021 | 0.6586 | 0.5278 | 0.5860 | 0.8473 | 0.6662 |
| Gradient Boosting - Enhanced | 0.8028 | 0.6627 | 0.5231 | 0.5847 | 0.8464 | 0.6610 |

### Generalization Analysis

| Configuration | Training AP | Validation AP | AP Gap |
|---|---:|---:|---:|
| Gradient Boosting - Baseline | 0.7530 | 0.6691 | 0.0839 |
| Gradient Boosting - Enhanced | 0.7586 | 0.6641 | 0.0944 |

### Key Findings

- The baseline configuration achieved the highest mean validation Average Precision among all 16 configurations evaluated through Batch 02.
- Gradient Boosting demonstrated substantially smaller generalization gaps than the initial Random Forest models.
- The enhanced feature set did not improve Average Precision.
- Mean fitting times were 2.6291 seconds for the baseline configuration and 3.9304 seconds for the enhanced configuration.
- Hyperparameter optimization and threshold selection remain pending.

## XGBoost

XGBoost was implemented using `XGBClassifier` with histogram-based tree construction, binary logistic loss and L2 regularization.

### Experiment Configurations

| Configuration | Feature Set | Imbalance Strategy |
|---|---|---|
| XGBoost - Baseline | Baseline | None |
| XGBoost - Enhanced | Enhanced | None |

### Initial Hyperparameters

| Parameter | Value |
|---|---|
| objective | binary:logistic |
| eval_metric | logloss |
| n_estimators | 200 |
| learning_rate | 0.05 |
| max_depth | 3 |
| min_child_weight | 1 |
| subsample | 1.0 |
| colsample_bytree | 1.0 |
| gamma | 0 |
| reg_alpha | 0 |
| reg_lambda | 1 |
| scale_pos_weight | 1 |
| tree_method | hist |
| random_state | 42 |
| n_jobs | 1 |

Numerical scaling is disabled. Positive-class weighting and additional regularization will be investigated during Phase 08.

### Cross-Validation Results

| Configuration | Accuracy | Precision | Recall | F1 | ROC AUC | Average Precision |
|---|---:|---:|---:|---:|---:|---:|
| XGBoost - Baseline | 0.8051 | 0.6691 | 0.5258 | 0.5887 | 0.8474 | 0.6689 |
| XGBoost - Enhanced | 0.8026 | 0.6639 | 0.5211 | 0.5836 | 0.8474 | 0.6652 |

### Out-of-Fold Results

| Configuration | Accuracy | Precision | Recall | F1 | ROC AUC | Average Precision |
|---|---:|---:|---:|---:|---:|---:|
| XGBoost - Baseline | 0.8051 | 0.6689 | 0.5258 | 0.5888 | 0.8469 | 0.6655 |
| XGBoost - Enhanced | 0.8026 | 0.6630 | 0.5211 | 0.5835 | 0.8469 | 0.6626 |

### Generalization Analysis

| Configuration | Training AP | Validation AP | AP Gap |
|---|---:|---:|---:|
| XGBoost - Baseline | 0.7269 | 0.6689 | 0.0579 |
| XGBoost - Enhanced | 0.7357 | 0.6652 | 0.0705 |

### Key Findings

- XGBoost - Baseline achieved the second-highest mean validation Average Precision across all evaluated configurations.
- The baseline configuration demonstrated the smallest generalization gap among the four boosting configurations.
- XGBoost achieved competitive predictive performance while requiring substantially less fitting time than Scikit-learn's Gradient Boosting implementation.
- The baseline configuration was approximately 4.83 times faster to fit than Gradient Boosting - Baseline in the experimental environment.
- The enhanced feature set did not improve Average Precision.
- Final model selection remains pending.

## Boosting Experiment Reports

The following reports were generated in `reports/advanced/`:

- `boosting_cv_results.csv`
- `boosting_cv_summary.csv`
- `boosting_oof_metrics.csv`
- `boosting_oof_predictions.csv`

The combined cross-validation, out-of-fold and business comparison reports were also updated.

## Boosting Automated Testing

Eighteen additional automated tests were implemented to verify model registration, classifier construction, default hyperparameters, unsupported class weighting, pipeline cloning, fitting, prediction probabilities and reproducibility.

All 135 project tests passed in 4.79 seconds.

## LightGBM

LightGBM was implemented using `LGBMClassifier` with leaf-wise tree growth, histogram-based feature processing, controlled tree complexity and L2 regularization.

### Experiment Configurations

| Configuration | Feature Set | Imbalance Strategy |
|---|---|---|
| LightGBM - Baseline | Baseline | None |
| LightGBM - Balanced | Baseline | Class weighting |
| LightGBM - Enhanced | Enhanced | None |

### Initial Hyperparameters

| Parameter | Value |
|---|---|
| objective | binary |
| boosting_type | gbdt |
| n_estimators | 200 |
| learning_rate | 0.05 |
| max_depth | 3 |
| num_leaves | 8 |
| min_child_samples | 20 |
| subsample | 1.0 |
| colsample_bytree | 1.0 |
| reg_alpha | 0.0 |
| reg_lambda | 1.0 |
| random_state | 42 |
| n_jobs | 1 |
| deterministic | True |
| force_col_wise | True |
| verbosity | -1 |

Numerical scaling is disabled. The existing one-hot encoded preprocessing pipeline is retained for consistency across model families.

### Cross-Validation Results

| Configuration | Accuracy | Balanced Accuracy | Precision | Recall | F1 | ROC AUC | Average Precision |
|---|---:|---:|---:|---:|---:|---:|---:|
| LightGBM - Balanced | 0.7524 | 0.7685 | 0.5217 | 0.8027 | 0.6323 | 0.8482 | 0.6683 |
| LightGBM - Baseline | 0.8039 | 0.7150 | 0.6648 | 0.5258 | 0.5870 | 0.8480 | 0.6669 |
| LightGBM - Enhanced | 0.8072 | 0.7195 | 0.6739 | 0.5324 | 0.5945 | 0.8470 | 0.6646 |

### Out-of-Fold Results

| Configuration | Accuracy | Balanced Accuracy | Precision | Recall | F1 | ROC AUC | Average Precision |
|---|---:|---:|---:|---:|---:|---:|---:|
| LightGBM - Balanced | 0.7524 | 0.7685 | 0.5217 | 0.8027 | 0.6324 | 0.8477 | 0.6644 |
| LightGBM - Baseline | 0.8039 | 0.7150 | 0.6650 | 0.5258 | 0.5872 | 0.8476 | 0.6639 |
| LightGBM - Enhanced | 0.8072 | 0.7195 | 0.6729 | 0.5324 | 0.5945 | 0.8465 | 0.6613 |

### Generalization Analysis

| Configuration | Training AP | Validation AP | AP Gap |
|---|---:|---:|---:|
| LightGBM - Balanced | 0.7195 | 0.6683 | 0.0512 |
| LightGBM - Baseline | 0.7261 | 0.6669 | 0.0592 |
| LightGBM - Enhanced | 0.7343 | 0.6646 | 0.0698 |

### Class Weighting Impact

Class weighting increased out-of-fold recall from 0.5258 to 0.8027 and F1 from 0.5872 to 0.6324.

The number of missed churners decreased from 709 to 295, while false-positive classifications increased from 396 to 1,100.

Average Precision increased slightly from 0.6639 to 0.6644.

### Feature Engineering Impact

The enhanced configuration improved out-of-fold accuracy, precision, recall and F1 relative to the baseline configuration. However, Average Precision decreased from 0.6639 to 0.6613.

### Key Findings

- LightGBM - Balanced ranked third among all nineteen cross-validation configurations.
- It achieved the highest mean validation recall, balanced accuracy, F1 and ROC AUC.
- It demonstrated the smallest observed Average Precision generalization gap among the boosting configurations.
- LightGBM demonstrated competitive predictive performance and efficient fitting times.
- Class weighting introduced a substantial precision-recall trade-off.
- Final model and classification threshold selection remain pending.

### Experiment Reports

The following reports were generated in `reports/advanced/`:

- `lightgbm_cv_results.csv`
- `lightgbm_cv_summary.csv`
- `lightgbm_oof_metrics.csv`
- `lightgbm_oof_predictions.csv`
- `lightgbm_impact.csv`

### Automated Testing

Thirteen additional automated tests were implemented to verify LightGBM registration, classifier construction, hyperparameters, class weighting, pipeline compatibility, prediction integrity and reproducibility.

All 148 project tests passed.

## Final Advanced Model Comparison

Seven model families and nineteen experimental configurations were evaluated using consistent stratified five-fold cross-validation.

### Best Configuration per Model Family

| Model Family | Best Configuration | Mean Validation AP |
|---|---|---:|
| Gradient Boosting | Baseline | 0.6691 |
| XGBoost | Baseline | 0.6689 |
| LightGBM | Balanced | 0.6683 |
| Logistic Regression | Enhanced | 0.6620 |
| Random Forest | Enhanced | 0.6208 |
| Decision Tree | Balanced | 0.3910 |
| Dummy | Baseline | 0.2654 |

### Generalization Findings

The initial Random Forest configurations demonstrated substantial training-validation performance gaps.

Gradient Boosting, XGBoost and LightGBM demonstrated smaller generalization gaps and stronger validation Average Precision.

LightGBM - Balanced achieved the smallest observed Average Precision generalization gap among the boosting configurations.

### Feature Engineering Findings

The enhanced feature set improved Average Precision for Logistic Regression, Decision Tree and Random Forest.

Gradient Boosting, XGBoost and LightGBM achieved higher Average Precision using the baseline feature set in the unweighted experiments.

Both feature sets are retained for subsequent model optimization.

### Class Weighting Findings

Class weighting improved recall across Logistic Regression, Decision Tree, Random Forest and LightGBM.

These improvements were accompanied by changes in precision, specificity and campaign coverage.

Classification threshold optimization is required before selecting a production decision strategy.

### Computational Efficiency

XGBoost and LightGBM demonstrated competitive predictive performance with shorter observed fitting times than Scikit-learn's Gradient Boosting implementation.

Logistic Regression remains an efficient and competitive benchmark.

### Preliminary Business Cost Analysis

An illustrative business cost simulation was performed using a missed-churn cost of 300 monetary units and a customer contact cost of 10 monetary units.

LightGBM - Balanced achieved the lowest simulated cost among the fifteen evaluated out-of-fold configurations at the default classification threshold.

These assumptions are illustrative and do not represent verified financial losses, realized savings or causal retention outcomes.

### Proposed Optimization Candidates

The following model families are proposed for Phase 08:

- Logistic Regression
- Random Forest
- Gradient Boosting
- XGBoost
- LightGBM

Decision Tree and Dummy remain reference benchmarks.

### Evaluation Coverage

| Item | Result |
|---|---:|
| Model families | 7 |
| Cross-validation configurations | 19 |
| Cross-validation fold evaluations | 95 |
| Out-of-fold configurations | 15 |
| Training customers | 5,634 |
| Held-out test customers | 1,409 |
| Automated tests passed | 148 |

### Final Comparison Reports

- `combined_cv_summary.csv`
- `combined_oof_metrics.csv`
- `combined_business_comparison.csv`
- `best_model_family_summary.csv`
- `feature_engineering_comparison.csv`
- `class_weighting_comparison.csv`
- `business_cost_comparison.csv`

### Conclusion

Gradient Boosting, XGBoost and LightGBM achieved competitive validation performance. Differences between the leading configurations were small and do not establish statistical superiority.

Final model selection is deferred until hyperparameter optimization and classification threshold analysis have been completed.

The held-out test dataset remains reserved for final evaluation in Phase 08.

### Best Configuration per Model Family

| Model Family | Best Configuration | Mean Validation AP |
|---|---|---:|
| Gradient Boosting | Baseline | 0.6691 |
| XGBoost | Baseline | 0.6689 |
| Logistic Regression | Enhanced | 0.6620 |
| Random Forest | Enhanced | 0.6208 |
| Decision Tree | Balanced | 0.3910 |
| Dummy | Baseline | 0.2654 |

### Preliminary Findings

- All four boosting configurations surpassed the previous Logistic Regression benchmark in mean validation Average Precision.
- Gradient Boosting and XGBoost demonstrated substantially smaller generalization gaps than the initial Random Forest configurations.
- XGBoost achieved competitive predictive performance with shorter fitting times.
- Feature engineering effectiveness varied across model families.
- Logistic Regression remains a competitive candidate due to its simplicity, interpretability and predictive performance.
- Improvements among the leading configurations are modest and do not establish statistical significance.
- Classification threshold optimization is required to investigate business-oriented precision and recall trade-offs.

### Evaluation Coverage

- Cross-validation configurations: 16
- Out-of-fold configurations: 12
- Training customers: 5,634
- Automated tests: 135

The held-out test dataset remains reserved for final evaluation.


## Conclusion

The initial Random Forest experiments establish an ensemble learning benchmark for subsequent advanced model development and hyperparameter optimization. Final model selection remains pending.