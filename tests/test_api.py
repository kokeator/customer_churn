"""Pruebas de integración para los endpoints FastAPI y la interfaz estática."""

import io

from fastapi.testclient import TestClient

from src.api.app import app

client = TestClient(app)

SAMPLE_CUSTOMER = {
    "gender": "Female",
    "SeniorCitizen": "0",
    "Partner": "No",
    "Dependents": "No",
    "tenure": 4,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 94.5,
    "TotalCharges": 378.0,
}


def test_index_and_health():
    r_index = client.get("/")
    assert r_index.status_code == 200
    assert "Churn Studio" in r_index.text

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    data = r_health.json()
    assert data["status"] == "ok"
    assert data["portfolio_size"] == 1409


def test_overview_metrics_hypotheses_portfolio():
    assert client.get("/api/overview").status_code == 200
    r_met = client.get("/api/model/metrics")
    assert r_met.status_code == 200
    assert len(r_met.json()["cv_results"]) == 8

    r_hyp = client.get("/api/hypotheses")
    assert r_hyp.status_code == 200
    assert len(r_hyp.json()["hypotheses"]) == 5

    r_port = client.get("/api/portfolio?risk_tier=Alto&limit=20")
    assert r_port.status_code == 200
    assert len(r_port.json()["items"]) <= 20
    assert all(row["risk_tier"] == "Alto" for row in r_port.json()["items"])


def test_predict_single_and_validation_error():
    r = client.post("/api/predict", json=SAMPLE_CUSTOMER)
    assert r.status_code == 200
    data = r.json()
    assert "churn_probability" in data
    assert "explanation" in data
    assert "what_if" in data

    bad = dict(SAMPLE_CUSTOMER, Contract="Lifetime-Free")
    r_bad = client.post("/api/predict", json=bad)
    assert r_bad.status_code == 422


def test_predict_batch_json_and_csv_upload():
    r_json = client.post("/api/predict/batch", json={"customers": [SAMPLE_CUSTOMER, SAMPLE_CUSTOMER]})
    assert r_json.status_code == 200
    assert r_json.json()["total_customers"] == 2

    r_sample = client.get("/api/portfolio/sample-csv?rows=25")
    assert r_sample.status_code == 200
    csv_bytes = r_sample.content

    r_csv = client.post(
        "/api/predict/batch",
        files={"file": ("sample.csv", io.BytesIO(csv_bytes), "text/csv")},
    )
    assert r_csv.status_code == 200
    assert r_csv.json()["total_customers"] == 25


def test_roi_simulate():
    r = client.post(
        "/api/roi-simulate",
        json={
            "threshold": 0.35,
            "offer_cost": 40.0,
            "save_rate": 0.30,
            "retention_months": 12,
        },
    )
    assert r.status_code == 200
    data = r.json()
    assert data["portfolio_size"] == 1409
    assert len(data["curve"]) > 20
    assert "net_benefit" in data["current"]


def test_run_app_model_compatibility_check(tmp_path):
    from run_app import _check_model_compatible
    from src.config import MODEL_PATH

    ok, reason = _check_model_compatible(MODEL_PATH)
    assert ok is True
    assert reason == ""

    missing = tmp_path / "missing.joblib"
    ok_missing, reason_missing = _check_model_compatible(missing)
    assert ok_missing is False
    assert reason_missing

    corrupt = tmp_path / "corrupt.joblib"
    corrupt.write_bytes(b"not a valid joblib pickle stream")
    ok_corrupt, reason_corrupt = _check_model_compatible(corrupt)
    assert ok_corrupt is False
    assert reason_corrupt
