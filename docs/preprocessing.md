# Data Preprocessing and Feature Engineering

## 1. Overview

The preprocessing subsystem of the Customer Retention Intelligence Platform converts raw telecommunications customer records into machine-learning-ready numerical representations.

The subsystem is implemented using reusable Scikit-learn-compatible transformers and pipelines to ensure consistent preprocessing during model training, validation and production inference.

## 2. Dataset

The project uses the Telco Customer Churn dataset containing 7,043 customer records.

| Dataset partition | Customers |
|---|---:|
| Training | 5,634 |
| Testing | 1,409 |
| Total | 7,043 |

The dataset was partitioned using stratified sampling to preserve the target class distribution.

All fitted preprocessing parameters are learned from training data only.

## 3. Raw Input Schema

The preprocessing pipeline accepts 19 raw customer predictors.

The customer identifier (`customerID`) and target variable (`Churn`) are excluded from the input feature matrix.

## 4. Data Cleaning

Implemented in `src/preprocessing.py` using `CustomerDataCleaner`.

The cleaner performs:

- DataFrame input validation
- Required feature validation
- Unexpected and duplicate column detection
- Canonical feature ordering
- Numerical data type conversion
- Conditional TotalCharges imputation
- Missing value validation
- Negative and non-finite numerical value detection
- Whole-month tenure validation
- Binary feature validation
- Categorical input validation

Missing TotalCharges values are replaced with zero only when customer tenure is zero.

Unexpected missing TotalCharges values associated with positive tenure are rejected.

Eight missing TotalCharges values were resolved in the training partition.

## 5. Feature Engineering

Implemented in `src/feature_engineering.py` using `CustomerFeatureEngineer`.

Seven domain-specific features are generated.

| Feature | Description |
|---|---|
| TotalServices | Number of subscribed services, including internet access |
| IsAutomaticPayment | Indicates whether automatic payment is enabled |
| HasInternetService | Indicates DSL or fiber optic internet access |
| HasTechSupport | Indicates technical support subscription |
| TenureGroup | Customer tenure category |
| AverageMonthlySpend | Historical total charges divided by tenure |
| ChargeDifference | Difference between historical charges and estimated charges based on the current monthly charge |

### Tenure Groups

| Tenure | Group |
|---|---|
| 0–6 months | 0-6 months |
| 7–12 months | 7-12 months |
| 13–24 months | 13-24 months |
| 25–48 months | 25-48 months |
| 49 months and above | 49+ months |

### Average Monthly Spend

For customers with positive tenure:

`AverageMonthlySpend = TotalCharges / tenure`

For zero-tenure customers, MonthlyCharges is used as a fallback to prevent division by zero.

### Charge Difference

`ChargeDifference = TotalCharges - (tenure × MonthlyCharges)`

Negative values are valid because historical charges may differ from the estimated charges based on the current monthly rate.

## 6. Feature Configuration

Feature groups are centrally defined in `src/feature_config.py`.

| Feature group | Baseline | Enhanced |
|---|---:|---:|
| Categorical | 15 | 16 |
| Numerical | 3 | 6 |
| Binary | 1 | 4 |
| Total | 19 | 26 |

## 7. Categorical Encoding

Categorical features are transformed using Scikit-learn's OneHotEncoder.

Configuration:

- `handle_unknown="ignore"`
- `sparse_output=False`
- `drop=None`
- `dtype=np.float64`

One-hot encoding was selected because the dataset primarily contains low-cardinality nominal categorical features.

Unknown nonempty string categories can be transformed without raising an encoding error. Their corresponding one-hot encoded columns contain zeros.

## 8. Numerical Scaling

Continuous and count-based numerical features are standardized using StandardScaler.

Scaling parameters are learned exclusively from the relevant training data.

Binary features are retained without scaling.

Numerical scaling can be disabled for model configurations that do not require standardization.

## 9. Preprocessing Architecture

flowchart TD
    A["Raw Customer Data — 19 Features"] --> B["CustomerDataCleaner"]
    B --> C{"Feature Set"}
    C -->|Baseline V1| E["ColumnTransformer"]
    C -->|Enhanced V2| D["CustomerFeatureEngineer"]
    D -->|26 Features| E
    E --> F["StandardScaler or Passthrough"]
    E --> G["OneHotEncoder"]
    E --> H["Binary Passthrough"]
    F --> I["Combined Numerical Matrix"]
    G --> I
    H --> I
    I --> J["Future Classification Model"]
    classDef future stroke-dasharray: 5 5
    class J future


### Baseline V1

Raw customer data → CustomerDataCleaner → ColumnTransformer → Numerical feature matrix

### Enhanced V2

Raw customer data → CustomerDataCleaner → CustomerFeatureEngineer → ColumnTransformer → Numerical feature matrix

The ColumnTransformer applies numerical scaling, categorical encoding and binary passthrough to the corresponding feature groups.

## 10. Transformed Feature Dimensions

The following dimensions were obtained using the complete training partition.

| Feature set | Customers | Input features | Output features |
|---|---:|---:|---:|
| Baseline V1 | 5,634 | 19 | 45 |
| Enhanced V2 | 5,634 | 19 | 56 |

The enhanced feature set contains 26 features before categorical encoding and numerical scaling.

Output dimensionality depends on the categories observed during fitting.

## 11. Pipeline Usage

```python
from src.preprocessing_pipeline import (
    build_preprocessing_pipeline
)

pipeline = build_preprocessing_pipeline(
    feature_set="enhanced",
    scale_numerical=True
)

X_train_transformed = pipeline.fit_transform(
    X_train_raw
)

feature_names = pipeline.get_feature_names_out()

X_new_transformed = pipeline.transform(
    new_customer_df
)
```

The pipeline must be fitted before transforming new customer records.

## 12. Data Leakage Prevention

The preprocessing architecture follows these principles:

- The test partition remains reserved for final model evaluation.
- Encoding categories and scaling parameters are learned from training data only.
- Preprocessing is fitted independently within each cross-validation training fold.
- Validation and inference data are transformed without refitting.
- Customer identifiers and target labels are excluded from model predictors.

During model development, preprocessing will be integrated directly into the classification pipeline.

## 13. Automated Testing

The preprocessing subsystem includes Pytest-based unit and integration tests.

Test coverage includes:

- Input schema validation
- Numerical conversion and imputation
- Invalid numerical and categorical inputs
- Feature engineering calculations
- Tenure group boundaries
- Fitted-state protection
- Feature name propagation
- Pipeline configuration
- Estimator cloning
- Single-customer transformation
- Unknown category handling
- Input column reordering
- Serialization and restoration
- Inference consistency

Run the automated tests from the project root:

```bash
python -m pytest tests/ -v
```

## 14. Pipeline Persistence

Joblib serialization is used to validate preprocessing persistence.

Serialization tests verify that numerical outputs and feature names remain consistent after saving and restoring a fitted pipeline.

Only trusted serialized artifacts should be loaded.

Permanent fitted artifacts will be generated during model development and deployment.

## 15. Known Limitations

- Previously unseen categories may not be accurately represented by existing domain-specific engineered features.
- The preprocessing subsystem does not yet provide complete business-domain validation for production API requests.
- Engineered features may introduce redundancy or multicollinearity.
- Additional features do not guarantee improved model performance.
- Serialized artifacts require compatible software environments.
- Automated tests cover important behaviours but do not establish complete code coverage.

Baseline and enhanced feature sets will be compared experimentally during model development.