"""HTTP client for the customer retention REST API."""

import httpx

import os

from dashboard.config import DASHBOARD_SETTINGS


class APIClientError(Exception):
    """Controlled dashboard API exception."""

    def __init__(self, message, status_code=None):

        super().__init__(message)

        self.status_code = status_code


class RetentionAPIClient:

    def __init__(
        self,
        base_url=None,
        timeout=None,
    ):

        self.base_url = (
            base_url or DASHBOARD_SETTINGS.api_base_url
        ).rstrip("/")

        self.timeout = (
            timeout
            if timeout is not None
            else DASHBOARD_SETTINGS.request_timeout
        )

    def _request(
        self,
        method,
        endpoint,
        params=None,
        payload=None,
    ):

        url = (
            f"{self.base_url}/"
            f"{endpoint.lstrip('/')}"
        )

        try:

            if os.getenv("RETENTION_EMBEDDED_API") == "1":

                from dashboard.embedded_api import (
                    get_embedded_api,
                )

                try:

                    backend = get_embedded_api()

                except Exception as exc:

                    raise APIClientError(
                        "Embedded backend initialization "
                        "failed. Check deployment settings."
                    ) from exc

                response = backend.request(
                    method=method,
                    url=url,
                    params=params,
                    payload=payload,
                    timeout=self.timeout,
                )

            else:

                with httpx.Client(
                    timeout=self.timeout
                ) as client:

                    response = client.request(
                        method=method,
                        url=url,
                        params=params,
                        json=payload,
                    )

            response.raise_for_status()

            return response.json()

        except httpx.TimeoutException as exc:

            raise APIClientError(
                "The backend request timed out."
            ) from exc

        except httpx.HTTPStatusError as exc:

            status_code = exc.response.status_code

            try:

                error_payload = exc.response.json()

                detail = (
                    error_payload.get(
                        "detail",
                        "API request failed.",
                    )

                    if isinstance(error_payload, dict)
                    else "API request failed."
                )

            except ValueError:

                detail = "API request failed."

            if not isinstance(detail, str):

                detail = (
                    "Request validation failed. "
                    "Please check your inputs."
                )

            raise APIClientError(
                message=detail,
                status_code=status_code,
            ) from exc

        except httpx.RequestError as exc:

            raise APIClientError(
                "Unable to connect to the backend API."
            ) from exc

        except ValueError as exc:

            raise APIClientError(
                "The backend returned an invalid response."
            ) from exc

    def get(self, endpoint, params=None):

        return self._request(
            method="GET",
            endpoint=endpoint,
            params=params,
        )

    def post(self, endpoint, payload):

        return self._request(
            method="POST",
            endpoint=endpoint,
            payload=payload,
        )

    # System endpoints

    def get_health(self):

        return self.get("/health")

    def get_readiness(self):

        return self.get("/ready")

    def get_model_info(self):

        return self.get("/model/info")

    # Customer endpoints

    def get_customers(self, offset=0, limit=20):

        return self.get(
            "/customers",
            params={
                "offset": offset,
                "limit": limit,
            },
        )

    def get_customer(self, customer_id):

        return self.get(
            f"/customers/{customer_id}"
        )

    def get_customer_snapshots(
        self,
        customer_id,
        offset=0,
        limit=20,
    ):

        return self.get(
            f"/customers/{customer_id}/snapshots",
            params={
                "offset": offset,
                "limit": limit,
            },
        )

    # Prediction endpoints

    def predict_customer(self, customer):

        return self.post(
            "/predictions/single",
            customer,
        )

    def predict_batch(self, customers):

        return self.post(
            "/predictions/batch",
            {"customers": customers},
        )

    def predict_stored_customer(
        self,
        snapshot_id,
        include_explanations=True,
    ):

        return self.post(
            "/predictions/stored",
            {
                "snapshot_id": snapshot_id,
                "include_explanations": include_explanations,
            },
        )

    def get_prediction(self, prediction_id):

        return self.get(
            f"/predictions/{prediction_id}"
        )

    # Explanation endpoints

    def explain_customer(self, customer, top_n=5):

        return self.post(
            "/explanations/single",
            {
                "customer": customer,
                "top_n": top_n,
            },
        )

    def get_stored_explanations(self, prediction_id):

        return self.get(
            f"/predictions/{prediction_id}/explanations"
        )

    # Analytics endpoints

    def get_customer_overview(self):

        return self.get("/analytics/overview")

    def get_batch_overview(self, batch_id):

        return self.get(
            f"/analytics/batches/{batch_id}"
        )

    def get_high_risk_customers(
        self,
        batch_id,
        minimum_probability=0.35,
        limit=20,
    ):

        return self.get(
            "/analytics/high-risk",
            params={
                "batch_id": batch_id,
                "minimum_probability": minimum_probability,
                "limit": limit,
            },
        )

    def get_risk_factors(self, batch_id):

        return self.get(
            "/analytics/risk-factors",
            params={"batch_id": batch_id},
        )

    # Retention endpoints

    def create_campaign(self, payload):

        return self.post(
            "/retention/campaigns",
            payload,
        )

    def get_campaigns(self, offset=0, limit=20):

        return self.get(
            "/retention/campaigns",
            params={
                "offset": offset,
                "limit": limit,
            },
        )

    def get_campaign(self, campaign_id):

        return self.get(
            f"/retention/campaigns/{campaign_id}"
        )

    def get_campaign_actions(
        self,
        campaign_id,
        offset=0,
        limit=20,
    ):

        return self.get(
            f"/retention/campaigns/{campaign_id}/actions",
            params={
                "offset": offset,
                "limit": limit,
            },
        )

    def evaluate_campaign(self, campaign_id, batch_id):

        return self.get(
            f"/retention/campaigns/{campaign_id}/evaluation",
            params={"batch_id": batch_id},
        )

    def get_prediction_batches(self, offset=0, limit=100):

        return self.get(
            "/analytics/batches",
            params={
                "offset": offset,
                "limit": limit,
            },
        )