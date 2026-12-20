"""Read-only API performance benchmarking."""

import json

from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np

from dashboard.api_client import RetentionAPIClient

from dashboard.components.customer_form import (
    DEFAULT_CUSTOMER,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

REPORT_PATH = (
    PROJECT_ROOT
    / "reports"
    / "quality"
    / "api_benchmark.json"
)


def benchmark(
    name,
    operation,
    repetitions,
    warmup=3,
    records_per_request=1,
):

    # Exclude initial warm-up calls.

    for _ in range(warmup):

        operation()

    durations = []

    for _ in range(repetitions):

        start = perf_counter()

        operation()

        elapsed = perf_counter() - start

        durations.append(elapsed)

    durations = np.asarray(
        durations,
        dtype=float,
    )

    total_seconds = float(
        durations.sum()
    )

    return {
        "operation": name,

        "repetitions": repetitions,

        "records_per_request":
            records_per_request,

        "mean_ms":
            float(durations.mean() * 1000),

        "median_ms":
            float(np.median(durations) * 1000),

        "p95_ms":
            float(
                np.percentile(durations, 95) * 1000
            ),

        "minimum_ms":
            float(durations.min() * 1000),

        "maximum_ms":
            float(durations.max() * 1000),

        "requests_per_second":
            repetitions / total_seconds,

        "records_per_second":
            (
                repetitions * records_per_request
                / total_seconds
            ),
    }


def main():

    api = RetentionAPIClient()

    readiness = api.get_readiness()

    if readiness["status"] != "ready":

        raise RuntimeError(
            "The backend is not ready."
        )

    customer = DEFAULT_CUSTOMER.copy()

    results = [
        benchmark(
            name="single_prediction",
            operation=lambda: api.predict_customer(
                customer
            ),
            repetitions=50,
        ),

        benchmark(
            name="batch_prediction_100",
            operation=lambda: api.predict_batch(
                [customer.copy() for _ in range(100)]
            ),
            repetitions=20,
            records_per_request=100,
        ),

        benchmark(
            name="batch_prediction_1000",
            operation=lambda: api.predict_batch(
                [customer.copy() for _ in range(1000)]
            ),
            repetitions=10,
            records_per_request=1000,
        ),

        benchmark(
            name="single_explanation",
            operation=lambda: api.explain_customer(
                customer,
                top_n=5,
            ),
            repetitions=50,
        ),

        benchmark(
            name="customer_overview",
            operation=api.get_customer_overview,
            repetitions=30,
        ),

        benchmark(
            name="prediction_batch_listing",
            operation=api.get_prediction_batches,
            repetitions=30,
        ),
    ]

    report = {
        "generated_at":
            datetime.now(timezone.utc).isoformat(),

        "model_information":
            api.get_model_info(),

        "benchmark_type":
            "sequential_local_api_requests",

        "results": results,
    }

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORT_PATH.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8",
    )

    print("\nAPI PERFORMANCE BENCHMARK\n")

    print(
        f"{'Operation':<30}"
        f"{'Mean (ms)':>12}"
        f"{'P95 (ms)':>12}"
        f"{'Records/s':>12}"
    )

    print("-" * 66)

    for result in results:

        print(
            f"{result['operation']:<30}"
            f"{result['mean_ms']:>12.2f}"
            f"{result['p95_ms']:>12.2f}"
            f"{result['records_per_second']:>12.2f}"
        )

    print(f"\nReport saved to: {REPORT_PATH}")


if __name__ == "__main__":

    main()