# Data Quality Assessment Report

## 1. Overview

**Project:** Customer Retention Intelligence Platform  
**Dataset:** IBM Telco Customer Churn  
**Phase:** 03 — Data Understanding and Quality Assessment

The objective of this assessment is to evaluate dataset structure, completeness, validity, consistency and suitability for machine learning development.

## 2. Dataset Summary

| Attribute | Value |
|---|---:|
| Customer records | 7,043 |
| Total columns | 21 |
| Unique customers | 7,043 |
| Candidate model features | 19 |
| Categorical features | 16 |
| Numerical features | 3 |
| Identifier columns | 1 |
| Target columns | 1 |

## 3. Schema and Identifier Integrity

- All expected columns are present.
- No unexpected columns were detected.
- No exact duplicate records were detected.
- No duplicate customer identifiers were detected.
- No missing or blank customer identifiers were detected.
- All customer identifiers satisfy the expected dataset-specific format.

## 4. Missing Value Assessment

No explicit missing values were initially detected in the raw dataset.

However, 11 blank values were identified in TotalCharges.

These values represent approximately 0.16% of the dataset.

All affected customers have zero tenure, suggesting a possible structural missingness mechanism.

The actual billing values cannot be independently verified.

## 5. Categorical Consistency

- No unexpected categorical values were detected.
- No invalid categorical cells were detected.
- No leading or trailing whitespace inconsistencies were detected.
- Phone service consistency checks passed.
- All six internet service consistency checks passed.

## 6. Numerical Assessment

| Feature | Minimum | Maximum | Mean | Median |
|---|---:|---:|---:|---:|
| tenure | 0 | 72 | 32.37 | 29.00 |
| MonthlyCharges | 18.25 | 118.75 | 64.76 | 70.35 |
| TotalCharges | 18.80 | 8684.80 | 2283.30 | 1397.48 |

TotalCharges contains 7,032 valid numerical observations and 11 missing values after numerical conversion.

## 7. Business Validation

All required numerical business validation rules passed.

No negative tenure, non-integer tenure, negative monthly charges or negative total charges were detected.

All zero-tenure customers have missing TotalCharges.

Every customer subscribes to phone service, internet service or both.

Differences between actual and estimated total charges were investigated but were not automatically classified as billing errors.

## 8. Outlier Assessment

| Feature | IQR Outliers | Z-score Outliers |
|---|---:|---:|
| tenure | 0 | 0 |
| MonthlyCharges | 0 | 0 |
| TotalCharges | 0 | 0 |

No statistical outliers were detected using the selected methods and thresholds.

No customer records were removed.

## 9. Target Variable Assessment

| Churn status | Customers | Percentage |
|---|---:|---:|
| No | 5,174 | 73.46% |
| Yes | 1,869 | 26.54% |

The majority-to-minority class ratio is approximately 2.77:1.

All target values are valid, and no missing target labels were detected.

Accuracy alone is insufficient for evaluating model performance.

## 10. Data Leakage Assessment

All structural leakage checks passed.

The customer identifier and target variable will be excluded from model inputs.

Learned preprocessing, feature selection and model optimization will be performed using training and validation data.

The dataset lacks sufficient temporal information to fully verify feature availability before churn events.

## 11. Data Quality Issue Register

| Issue ID | Description | Affected records | Status |
|---|---|---:|---|
| DQ-001 | TotalCharges stored as a string | Entire column | Resolution pending |
| DQ-002 | Hidden missing TotalCharges values | 11 | Investigated |

## 12. Reusable Data Validation

A reusable validation module has been implemented in `src/data_validation.py`.

The module includes schema, identifier, categorical, numerical and service consistency validation.

Validation results distinguish errors from warnings.

## 13. Recommended Next Actions

- Establish stratified training and testing datasets.
- Conduct exploratory data analysis using training data for model-related decisions.
- Determine an appropriate treatment for missing TotalCharges.
- Implement reusable preprocessing pipelines.
- Develop and evaluate baseline classification models.

## 14. Conclusion

The dataset has passed the investigated structural and business validation checks and is suitable for further exploratory analysis.

Two related financial data quality issues remain pending preprocessing.

The original dataset has been preserved without modification.