# Raw Dataset Documentation

## Dataset Name

IBM Telco Customer Churn

## Source

https://www.kaggle.com/datasets/blastchar/telco-customer-churn

## Dataset Description

The dataset contains customer information from a fictional telecommunications company, including demographic characteristics, subscribed services, account information, billing details and churn outcomes.

## Dataset Metadata

| Property | Value |
|---|---|
| Original filename | WA_Fn-UseC_-Telco-Customer-Churn.csv |
| Project filename | telco_customer_churn.csv |
| File format | CSV |
| File size | 977,501 bytes |
| Rows | 7,043 |
| Columns | 21 |
| Target variable | Churn |
| Positive class | Yes |
| Negative class | No |

## Dataset Fingerprint

Hash algorithm: SHA-256

```text
88BE4B93FBE0CC83421AF1C503794C97C342ECA914C1576DB7C276E61D61358A
```

## Target Distribution

| Churn | Customer Count | Percentage |
|---|---:|---:|
| No | 5,174 | 73.46% |
| Yes | 1,869 | 26.54% |
| Total | 7,043 | 100.00% |

## Acquisition Instructions

1. Visit the Kaggle dataset source.
2. Download the dataset.
3. Extract the downloaded archive.
4. Rename the CSV file to `telco_customer_churn.csv`.
5. Place the file inside the `data/raw/` directory.

## Dataset Verification

From the project root, execute:

```powershell
Get-Item data/raw/telco_customer_churn.csv
```

Verify the SHA-256 fingerprint:

```powershell
(Get-FileHash data/raw/telco_customer_churn.csv -Algorithm SHA256).Hash
```

Compare the returned hash with the recorded dataset fingerprint.

## Data Management Policy

- Preserve the original dataset contents.
- Do not manually modify the raw CSV file.
- Perform data cleaning and transformation using reproducible Python code.
- Store derived datasets separately in `data/processed/`.
- Do not commit the raw CSV to GitHub while redistribution permissions remain unverified.

## Dataset Limitations

The dataset represents a static sample of customer information and churn outcomes. It does not provide sufficient longitudinal information to establish a rigorous future prediction window or measure the causal effectiveness of retention interventions.