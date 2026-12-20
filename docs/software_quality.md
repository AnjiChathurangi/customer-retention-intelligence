# Software Quality Assurance and Performance Benchmarking

## 1. Introduction

Phase 14 focuses on improving the reliability, maintainability, security and performance of the Customer Retention Intelligence Platform through systematic software quality assurance.

The platform was evaluated across its machine learning, database, backend API and interactive dashboard components using automated testing, code coverage analysis, static security analysis, dependency vulnerability auditing and performance benchmarking.

## 2. Quality Assurance Objectives

The primary objectives of this phase were to:

- Validate the functionality of individual software components.
- Verify integration between application layers.
- Improve overall automated test coverage to at least 80%.
- Validate data integrity and database transaction behavior.
- Ensure consistent machine learning predictions across application interfaces.
- Identify potential security vulnerabilities.
- Evaluate API response times and batch prediction performance.
- Establish reproducible quality verification procedures.
- Prepare the platform for containerization and continuous integration.

## 3. Quality Assurance Technologies

| Technology | Purpose |
|---|---|
| Pytest | Automated unit and integration testing |
| pytest-cov | Test coverage integration |
| Coverage.py | Statement and branch coverage measurement |
| Streamlit AppTest | Automated dashboard interaction testing |
| FastAPI TestClient | Backend API testing |
| HTTPX | HTTP communication and API contract testing |
| unittest.mock | Dependency mocking and isolation |
| Bandit | Python static security analysis |
| pip-audit | Dependency vulnerability auditing |
| Alembic | Database migration consistency verification |
| Python time.perf_counter | Performance benchmarking |

## 4. Testing Architecture

The platform uses multiple testing levels to validate functionality across individual components and integrated application workflows.

### 4.1 Unit Testing

Unit tests validate individual functions, classes and services independently.

Tested components include:

- Dataset validation.
- Stratified data splitting.
- Data preprocessing.
- Feature engineering.
- Machine learning model training.
- Model evaluation.
- Hyperparameter optimization.
- Probability calibration.
- Decision threshold optimization.
- Prediction services.
- Explainability services.
- Experiment tracking.
- Model registry management.
- Database configuration.
- Dashboard input validation.
- API client functionality.

### 4.2 Integration Testing

Integration tests validate interactions between software components and external infrastructure.

Integration testing covers:

- PostgreSQL database connectivity.
- Database repositories.
- Customer data ingestion.
- Database transaction management.
- Duplicate ingestion prevention.
- Transaction rollback behavior.
- Stored customer predictions.
- Prediction explanation persistence.
- Retention campaign generation.
- Historical campaign evaluation.
- Backend API and database interactions.
- Dashboard and backend API contracts.

Database integration tests use a dedicated test database named `customer_retention_test`.

Test transactions are isolated and rolled back after execution to prevent persistent modification of application data.

Database integration tests are enabled explicitly using the `RUN_DB_INTEGRATION_TESTS` environment variable.

### 4.3 API Testing

Backend API testing verifies:

- Request schema validation.
- Response structure.
- HTTP status codes.
- Single customer predictions.
- Batch predictions.
- Stored customer predictions.
- Customer record retrieval.
- Prediction explanation endpoints.
- Customer analytics endpoints.
- Retention campaign endpoints.
- Error handling.
- Invalid request rejection.

### 4.4 Dashboard Testing

Streamlit AppTest is used to validate dashboard behavior without requiring a running browser or live backend server.

Mocked API responses isolate dashboard functionality from external infrastructure.

Dashboard testing includes:

- Executive overview metrics.
- Customer profile visualization.
- Customer search and pagination.
- Customer selection.
- Customer snapshot history.
- Risk analytics and probability filtering.
- Prediction batch selection.
- Feature importance ranking.
- SHAP explanation provenance filtering.
- Manual customer predictions.
- Batch input validation.
- Customer explanation generation.
- Session state management.
- Cached response management.
- Backend connectivity indicators.
- API error handling.
- API endpoint request contracts.

A 30-second AppTest timeout is used to reduce test instability caused by application initialization and coverage instrumentation.

## 5. Automated Testing Results

The initial quality assurance assessment contained 796 passing automated tests.

Additional testing was implemented to improve coverage of data quality, database ingestion and dashboard components.

| Testing Stage | Additional Tests | Cumulative Tests |
|---|---:|---:|
| Initial quality assessment | — | 796 |
| Data validation, splitting and ingestion | 160 | 956 |
| Overview, customer explorer and risk analytics | 28 | 984 |
| Explainability, layout and API client | 38 | 1,022 |

### Final Test Results

| Metric | Result |
|---|---:|
| Total tests | 1,022 |
| Passed tests | 1,022 |
| Failed tests | 0 |
| Test execution status | Successful |

The final automated test suite validates the platform across machine learning, database, backend API and dashboard layers.

## 6. Code Coverage Analysis

Code coverage is measured using pytest-cov and Coverage.py.

Both statement coverage and branch coverage are enabled to evaluate executed source code and conditional execution paths.

### 6.1 Coverage Scope

The coverage analysis includes:

- `src/`
- `dashboard/`

Package initialization files and explicitly configured non-executable entry-point conditions are excluded according to the coverage configuration.

### 6.2 Coverage Improvement

| Assessment Stage | Overall Coverage |
|---|---:|
| Initial quality assessment | 67.10% |
| Data quality and ingestion testing | 73.26% |
| Final dashboard coverage improvements | 80.52% |

The overall code coverage increased by 13.42 percentage points.

### 6.3 Data Quality Coverage

| Module | Initial Coverage | Final Coverage |
|---|---:|---:|
| `src/data_validation.py` | 13.39% | 100.00% |
| `src/data_split.py` | 0.00% | 100.00% |
| `src/database/ingestion.py` | 0.00% | 100.00% |

All three modules achieved complete statement and branch coverage.

The associated 160 automated tests validate dataset integrity, numerical and categorical constraints, service consistency, reproducible data splitting, ingestion behavior, duplicate prevention and transaction rollback.

### 6.4 Coverage Quality Gate

| Metric | Value |
|---|---:|
| Minimum required coverage | 80.00% |
| Final achieved coverage | 80.52% |
| Margin above target | 0.52 percentage points |
| Quality gate status | Passed |

The minimum coverage threshold is configured in `.coveragerc` and can be enforced during automated regression testing.

The same full-suite coverage requirement will be incorporated into the continuous integration workflow during Phase 15.

### 6.5 Coverage Reports

Coverage reports are generated in the following formats:

- Terminal coverage summary.
- HTML coverage report.
- Machine-readable JSON report.

Report locations:

- `reports/quality/coverage_html/index.html`
- `reports/quality/coverage.json`

The JSON report is retained as a reproducible project quality artifact.

Generated HTML reports and the local `.coverage` database are excluded from version control.

## 7. Security Analysis

### 7.1 Static Security Analysis

Bandit was used to identify potential security issues in Python source code.

| Severity | Findings |
|---|---:|
| High | 0 |
| Medium | 0 |
| Low | 33 |

The low-severity findings were reviewed.

| Finding | Count | Assessment |
|---|---:|---|
| B101 — Assert used | 31 | Assertions in development validation scripts |
| B105 — Possible hardcoded password | 2 | False positives associated with environment variable names |

The assertions are used in validation scripts rather than production security controls. These scripts are intended to run without Python optimization mode.

The password-related findings refer to environment variable identifiers rather than embedded database credentials.

No medium- or high-severity findings were identified during the assessment.

### 7.2 Dependency Vulnerability Auditing

The pip-audit tool was used to inspect installed Python dependencies for known security vulnerabilities.

No known vulnerabilities were detected at the time of the assessment.

Dependency vulnerability auditing should be repeated regularly because new vulnerabilities may be disclosed after the initial assessment.

### 7.3 Credential Management

The platform uses environment variables for database configuration and credentials.

Security measures include:

- Exclusion of `.env` files from version control.
- Provision of `.env.example` as a configuration template.
- Separate application and database migration credentials.
- Restricted database application privileges.
- Prevention of application-level schema modification.
- Separation of application and test databases.

The tracked-file inspection did not identify tracked private key or certificate files matching the inspected extensions.

The inspection covered the current tracked repository files and was not a comprehensive Git history secret scan.

## 8. Performance Benchmarking

### 8.1 Benchmarking Objectives

Performance benchmarking was conducted to evaluate the responsiveness of key backend API operations.

The assessment included:

- Single customer prediction.
- Batch prediction with 100 customers.
- Batch prediction with 1,000 customers.
- Single customer explanation.
- Customer overview analytics.
- Prediction batch listing.

### 8.2 Benchmarking Methodology

The benchmark was executed against the locally running FastAPI backend using sequential requests and synthetic prediction inputs.

The following metrics were recorded:

- Mean response latency.
- 95th percentile response latency.
- Prediction throughput where applicable.
- Performance target compliance.

The 95th percentile latency represents the response time at or below which approximately 95% of measured requests completed.

### 8.3 Performance Results

| Operation | Mean Latency | P95 Latency | P95 Target | Status |
|---|---:|---:|---:|---|
| Single prediction | 372.35 ms | 513.59 ms | 500 ms | Not achieved |
| Batch prediction — 100 customers | 351.03 ms | 393.27 ms | 2,000 ms | Achieved |
| Batch prediction — 1,000 customers | 373.06 ms | 386.40 ms | 5,000 ms | Achieved |
| Single explanation | 442.01 ms | 457.50 ms | 1,000 ms | Achieved |
| Customer overview | 326.07 ms | 373.40 ms | 1,000 ms | Achieved |
| Prediction batch listing | 578.79 ms | 675.30 ms | 1,000 ms | Achieved |

Five of the six defined performance targets were achieved.

The single prediction operation exceeded its P95 latency target by 13.59 milliseconds.

### 8.4 Prediction Throughput

| Operation | Approximate Throughput |
|---|---:|
| Single prediction | 2.69 records/second |
| Batch prediction — 100 customers | 284.87 records/second |
| Batch prediction — 1,000 customers | 2,680.52 records/second |

The results demonstrate the efficiency of batch prediction compared with sequential individual prediction requests.

### 8.5 Benchmarking Limitations

The benchmark represents local development performance under sequential request conditions.

The assessment does not establish:

- Concurrent user capacity.
- Maximum sustained throughput.
- Production infrastructure performance.
- High-load system stability.
- Distributed deployment performance.

Further load testing and production infrastructure benchmarking would be required before enterprise deployment.

### 8.6 Benchmark Artifacts

Benchmark implementation:

- `scripts/benchmark_api.py`

Benchmark results:

- `reports/quality/api_benchmark.json`

## 9. Software Quality Improvements

Several improvements were implemented during Phase 14.

### 9.1 API Error Handling

The dashboard API client was improved to handle non-dictionary JSON error responses safely.

This prevents unexpected attribute errors when the backend returns error payloads that do not follow the standard dictionary structure.

### 9.2 Database Ingestion Validation

Additional automated tests were implemented to validate:

- Dataset partition sizes.
- Required columns.
- Customer identifier uniqueness.
- Target label consistency.
- Numerical value constraints.
- Snapshot record construction.
- Batch processing.
- Duplicate ingestion prevention.
- Transaction rollback.

### 9.3 Dashboard Reliability

Additional dashboard tests validate:

- Correct business metric calculations.
- Empty dataset handling.
- Customer profile selection.
- Customer filtering and pagination.
- Risk ranking.
- Explanation method separation.
- Cached response invalidation.
- Session state consistency.
- Backend failure handling.

The AppTest timeout was increased to accommodate full regression testing with coverage instrumentation.

### 9.4 API Contract Verification

Parameterized endpoint tests validate HTTP methods, endpoint paths, query parameters and request payloads.

These tests complement existing HTTP transport tests and cross-layer API integration tests.

## 10. Additional Quality Verification

The following checks were completed during the quality assurance phase.

| Verification | Result |
|---|---|
| Python dependency consistency | Passed |
| Python source compilation | Passed |
| Alembic migration consistency | Passed |
| Database integration testing | Passed |
| Static security analysis | Completed |
| Dependency vulnerability auditing | Passed |
| Minimum code coverage requirement | Passed |
| Performance benchmarking | 5 of 6 targets achieved |

Dependency consistency was verified using `pip check`.

Source compilation was verified using `compileall`.

Database migration consistency was verified using `alembic check`.

No additional database migration operations were detected during the migration consistency assessment.

## 11. Reproducing Quality Verification

All commands should be executed from the project root using the configured Python virtual environment.

### 11.1 Install Development Dependencies

```powershell
python -m pip install -r requirements-dev.txt
```

### 11.2 Execute Standard Automated Tests

```powershell
python -m pytest tests/ -q
```

Database integration tests are excluded unless explicitly enabled.

### 11.3 Execute Full Regression Testing

```powershell
$env:RUN_DB_INTEGRATION_TESTS="1"

python -m pytest tests/ -q `
    --cov=src `
    --cov=dashboard `
    --cov-report=term-missing `
    --cov-report=html `
    --cov-report=json:reports/quality/coverage.json `
    --cov-fail-under=80

Remove-Item Env:RUN_DB_INTEGRATION_TESTS
```

The dedicated PostgreSQL test database must be available and correctly configured before executing database integration tests.

### 11.4 View Coverage Report

```powershell
Start-Process reports/quality/coverage_html/index.html
```

### 11.5 Static Security Analysis

```powershell
python -m bandit -r src dashboard scripts
```

### 11.6 Dependency Vulnerability Audit

```powershell
python -m pip_audit
```

### 11.7 Dependency Consistency

```powershell
python -m pip check
```

### 11.8 Source Compilation

```powershell
python -m compileall src dashboard scripts
```

### 11.9 Database Migration Consistency

```powershell
python -m alembic check
```

### 11.10 Performance Benchmarking

Start the backend API before executing the benchmark.

```powershell
python scripts/benchmark_api.py
```

## 12. Quality Assurance Limitations and Future Improvements

Although the platform achieved its minimum coverage requirement, code coverage alone does not guarantee software correctness.

Remaining improvement opportunities include:

- Increasing coverage of retention and batch prediction dashboard workflows.
- Expanding historical experiment tracking tests.
- Increasing coverage of model explainability utilities.
- Improving customer selection state handling when search results are empty.
- Improving single prediction response latency.
- Implementing concurrent API load testing.
- Implementing comprehensive repository secret scanning.
- Introducing automated dependency vulnerability monitoring.
- Integrating quality checks into continuous integration.
- Introducing production authentication, authorization and deployment security controls.

Existing third-party dependency warnings should be monitored during future dependency upgrades.

## 13. Phase Completion Summary

Phase 14 established a structured software quality assurance process for the Customer Retention Intelligence Platform.

Key achievements include:

- Successfully executing 1,022 automated tests.
- Increasing overall code coverage from 67.10% to 80.52%.
- Achieving 100% coverage for data validation, data splitting and database ingestion.
- Establishing an 80% minimum code coverage requirement.
- Validating integration between machine learning, database, API and dashboard components.
- Completing static security analysis without medium- or high-severity findings.
- Completing dependency vulnerability auditing.
- Evaluating backend performance against six defined latency targets.
- Achieving five of the six performance targets.
- Preparing reproducible quality verification procedures.

The platform is ready to proceed to Phase 15, which focuses on Docker containerization, service orchestration and continuous integration.