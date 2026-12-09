# Exploratory Data Analysis Report

## Customer Retention Intelligence Platform

## 1. Executive Summary

Exploratory data analysis was conducted to identify customer characteristics, service subscriptions, financial patterns and contractual arrangements associated with customer churn.

The analysis identified customer tenure, contract type, online security, technical support, internet service and payment method as important characteristics associated with observed churn.

Early-stage customers using month-to-month contracts represent a particularly important segment for retention investigation.

## 2. Dataset Partitioning

A reproducible stratified train-test split was implemented using an 80:20 ratio and random state 42.

| Dataset | Customers | Not Churned | Churned | Churn Rate |
|---|---:|---:|---:|---:|
| Original | 7,043 | 5,174 | 1,869 | 26.54% |
| Training | 5,634 | 4,139 | 1,495 | 26.54% |
| Testing | 1,409 | 1,035 | 374 | 26.54% |

All customer records were preserved, customer identifiers remained unique, and no overlapping customers were identified between partitions.

Target-informed exploratory analysis was restricted to the training dataset.

## 3. Customer Tenure Analysis

| Tenure Group | Customers | Churned | Churn Rate |
|---|---:|---:|---:|
| 0–6 months | 1,170 | 611 | 52.22% |
| 7–12 months | 567 | 211 | 37.21% |
| 13–24 months | 818 | 234 | 28.61% |
| 25–48 months | 1,290 | 261 | 20.23% |
| 49+ months | 1,789 | 178 | 9.95% |

Observed churn rates decrease consistently as customer tenure increases.

![Churn by Tenure](figures/churn_by_tenure_group.png)

## 4. Contract Analysis

| Contract Type | Customers | Churned | Churn Rate |
|---|---:|---:|---:|
| Month-to-month | 3,102 | 1,326 | 42.75% |
| One year | 1,173 | 130 | 11.08% |
| Two year | 1,359 | 39 | 2.87% |

Month-to-month customers account for approximately 88.70% of churned customers.

![Churn by Contract](figures/churn_by_contract.png)

## 5. Customer Service Analysis

Fiber optic customers have an observed churn rate of 42.09%, compared with 18.69% for DSL customers and 7.25% for customers without internet service.

Among internet subscribers, customers without technical support have a churn rate of 41.75%, compared with 15.16% for customers with technical support.

These findings motivate further investigation of customer service engagement and support requirements.

![Service Analysis](figures/churn_by_services.png)

## 6. Financial and Payment Analysis

Monthly charge groups were constructed using training-data quartiles.

| Charge Group | Churn Rate |
|---|---:|
| Low | 10.93% |
| Medium | 24.98% |
| High | 36.98% |
| Very High | 33.29% |

The relationship between monthly charges and churn appears potentially nonlinear.

Electronic check users have the highest observed churn rate at 45.74%. Automatic bank transfer and automatic credit card users have substantially lower observed churn rates.

![Monthly Charge Analysis](figures/churn_by_monthly_charges.png)

## 7. Multivariate Analysis

The combined analysis of tenure and contract type identified customers with month-to-month contracts and tenure of six months or less as a particularly important segment, with an observed churn rate of 54.37%.

Month-to-month customers have higher observed churn rates across all tenure groups.

Zero observed churn in some contract-tenure combinations should be interpreted alongside segment sample sizes.

![Contract and Tenure](figures/contract_tenure_heatmap.png)

## 8. Statistical Feature Associations

### Numerical Correlations

| Feature | Pearson Correlation with Churn |
|---|---:|
| tenure | -0.346 |
| TotalCharges | -0.195 |
| MonthlyCharges | 0.198 |

### Leading Categorical Associations

| Feature | Cramér's V |
|---|---:|
| Contract | 0.411 |
| OnlineSecurity | 0.351 |
| TechSupport | 0.345 |
| InternetService | 0.327 |
| PaymentMethod | 0.311 |

Individual statistical associations will not be used as the sole basis for feature selection.

![Numerical Correlations](figures/numerical_correlation_heatmap.png)

![Categorical Associations](figures/categorical_churn_associations.png)

## 9. Business and Financial Indicators

| Indicator | Value |
|---|---:|
| Training Customers | 5,634 |
| Churned Customers | 1,495 |
| Retained Customers | 4,139 |
| Churn Rate | 26.54% |
| Retention Rate | 73.46% |
| Total Monthly Charges | 365,815.40 |
| Monthly Charges Associated with Churn | 111,915.95 |
| Average Monthly Charge — Churned | 74.86 |
| Average Monthly Charge — Retained | 61.34 |
| Churned Customer Charge Share | 30.59% |

Financial indicators describe the monthly charges associated with observed customer churn. They do not represent verified realized revenue losses.

## 10. Customer Segmentation

| Segment | Customers | Churned | Churn Rate |
|---|---:|---:|---:|
| Early-stage monthly | 1,594 | 814 | 51.07% |
| Established monthly | 1,508 | 512 | 33.95% |
| Annual contract | 1,173 | 130 | 11.08% |
| Two-year contract | 1,359 | 39 | 2.87% |

Early-stage monthly customers account for approximately 54.45% of all churned customers and 49.08% of monthly charges associated with churn.

![Customer Retention Priorities](figures/segment_retention_priorities.png)

## 11. Proposed Business Actions

- Investigate proactive onboarding and customer support for early-stage monthly customers.
- Evaluate appropriate contract and loyalty offers.
- Investigate service quality and support requirements among fiber optic customers.
- Evaluate customer payment experiences and automatic payment options.
- Consider customer financial exposure alongside predicted churn risk.

These actions are hypotheses for business investigation rather than proven causal interventions.

## 12. Feature Engineering Recommendations

Two feature configurations will be developed:

- V1: Original customer features with appropriate cleaning and preprocessing.
- V2: Original features combined with domain-specific engineered features.

Potential engineered features include service counts, automatic payment indicators, customer lifecycle groups and financial relationship features.

Their predictive usefulness will be evaluated through consistent cross-validation experiments.

## 13. Data Integrity and Limitations

All seven EDA integrity checks passed.

- Training records were preserved.
- Original training columns were preserved.
- No test customers were included in exploratory analysis.
- Binary churn indicators were valid.
- All customers were assigned tenure groups.
- All customers were assigned charge groups.
- All customers were assigned business segments.

The dataset is observational and does not establish causal relationships, intervention effectiveness or a verified prospective churn prediction horizon.

Missing TotalCharges values remain pending preprocessing.

## 14. Conclusion

The exploratory analysis established meaningful relationships between customer characteristics and observed churn, identified business retention opportunities and provided evidence for subsequent feature engineering and machine learning development.

The reserved test dataset will remain independent of model selection and optimization.