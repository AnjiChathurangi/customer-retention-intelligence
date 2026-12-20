"""Read-only smoke tests for the running REST API."""

import math

import httpx


BASE_URL = "http://127.0.0.1:8000/api/v1"


CUSTOMER = {

    "gender": "Female",

    "SeniorCitizen": 0,

    "Partner": "No",

    "Dependents": "No",

    "tenure": 12,

    "PhoneService": "Yes",

    "MultipleLines": "No",

    "InternetService": "Fiber optic",

    "OnlineSecurity": "No",

    "OnlineBackup": "Yes",

    "DeviceProtection": "No",

    "TechSupport": "No",

    "StreamingTV": "Yes",

    "StreamingMovies": "No",

    "Contract": "Month-to-month",

    "PaperlessBilling": "Yes",

    "PaymentMethod": "Electronic check",

    "MonthlyCharges": 85.5,

    "TotalCharges": 1026.0,
}


def validate_api():

    with httpx.Client(

        base_url=BASE_URL,

        timeout=60,

    ) as client:

        def get(path, **kwargs):

            response = client.get(path, **kwargs)

            response.raise_for_status()

            print(f"PASS GET {path}")

            return response.json()


        def post(path, payload):

            response = client.post(

                path,

                json=payload,
            )

            response.raise_for_status()

            print(f"PASS POST {path}")

            return response.json()


        health = get("/health")

        assert health["status"] == "healthy"

        readiness = get("/ready")

        assert readiness["status"] == "ready"

        model = get("/model/info")

        assert model["model_version"] == "1.0.0"

        assert model["explanation_version"] == "1.1.0"

        customers = get(

            "/customers",

            params={"limit": 5},
        )

        assert customers["total"] == 7043

        assert len(customers["customers"]) == 5

        customer_id = customers["customers"][0]["id"]

        customer = get(
            f"/customers/{customer_id}"
        )

        assert customer["latest_snapshot"] is not None

        snapshots = get(
            f"/customers/{customer_id}/snapshots"
        )

        assert len(snapshots) >= 1

        single = post(

            "/predictions/single",

            CUSTOMER,
        )

        assert single["predicted_churn"] == 1

        assert math.isclose(

            single["churn_probability"],

            0.603224,

            abs_tol=1e-6,
        )

        batch = post(

            "/predictions/batch",

            {"customers": [CUSTOMER, CUSTOMER]},
        )

        assert batch["total_customers"] == 2

        assert batch["predicted_churners"] == 2

        explanation = post(

            "/explanations/single",

            {

                "customer": CUSTOMER,

                "top_n": 5,
            },
        )

        assert len(
            explanation["all_feature_contributions"]
        ) == 26

        assert explanation["explanation_version"] == "1.1.0"

        assert abs(
            explanation["reconstruction_error"]
        ) < 1e-7

        assert math.isclose(

            explanation["churn_probability"],

            single["churn_probability"],

            abs_tol=1e-12,

            rel_tol=0,
        )

        overview = get("/analytics/overview")

        assert overview["total_customers"] == 7043

        campaigns = get("/retention/campaigns")

        campaign = next(

            item for item in campaigns

            if item["campaign_name"]
            == "Telco Retention Campaign v1"
        )

        campaign_id = campaign["id"]

        get(
            f"/retention/campaigns/{campaign_id}"
        )

        actions = get(

            f"/retention/campaigns/{campaign_id}/actions",

            params={"limit": 5},
        )

        assert len(actions) == 5

        prediction_id = actions[0]["prediction_id"]

        prediction = get(
            f"/predictions/{prediction_id}"
        )

        batch_id = prediction["batch_id"]

        stored_explanations = get(

            f"/predictions/{prediction_id}/explanations"
        )

        assert len(stored_explanations) == 26

        batch_overview = get(

            f"/analytics/batches/{batch_id}"
        )

        assert batch_overview["total_predictions"] == 1409

        high_risk = get(

            "/analytics/high-risk",

            params={

                "batch_id": batch_id,

                "limit": 10,
            },
        )

        assert len(high_risk) == 10

        risk_factors = get(

            "/analytics/risk-factors",

            params={"batch_id": batch_id},
        )

        assert len(risk_factors) == 26

        evaluation = get(

            f"/retention/campaigns/{campaign_id}/evaluation",

            params={"batch_id": batch_id},
        )

        assert evaluation["customers_flagged"] == 422

        assert math.isclose(

            evaluation["net_savings"],

            18190,

            abs_tol=0.01,
        )

        invalid_customer = {

            **CUSTOMER,

            "tenure": -1,
        }

        response = client.post(

            "/predictions/single",

            json=invalid_customer,
        )

        assert response.status_code == 422

        print("PASS Invalid customer validation")

        response = client.get("/customers/0")

        assert response.status_code == 422

        print("PASS Invalid customer ID validation")

        response = client.get("/customers/999999999")

        assert response.status_code == 404

        print("PASS Missing customer validation")

    print("\nALL API SMOKE TESTS PASSED")


if __name__ == "__main__":

    validate_api()