"""Centralized dashboard configuration."""

import os

from dataclasses import dataclass


@dataclass(frozen=True)
class DashboardSettings:

    app_title: str = "Customer Retention Intelligence"

    app_icon: str = "📊"

    api_base_url: str = os.getenv(
        "RETENTION_API_URL",
        "http://127.0.0.1:8000/api/v1",
    ).rstrip("/")

    request_timeout: float = 60.0

    cache_ttl: int = 60

    default_page_size: int = 20

    max_page_size: int = 100

    primary_color: str = "#169C8D"

    churn_color: str = "#E9A23B"

    retained_color: str = "#169C8D"


DASHBOARD_SETTINGS = DashboardSettings()