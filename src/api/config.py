"""Configuration for the customer retention REST API."""

from dataclasses import dataclass


@dataclass(frozen=True)
class APISettings:

    title: str = (
        "Customer Retention Intelligence API"
    )

    description: str = (
        "REST API for customer churn prediction, "
        "explainable machine learning, customer "
        "risk analytics and retention campaigns."
    )

    version: str = "1.0.0"

    api_prefix: str = "/api/v1"

    max_batch_size: int = 1000

    max_page_size: int = 100

    max_explanation_top_n: int = 26


API_SETTINGS = APISettings()