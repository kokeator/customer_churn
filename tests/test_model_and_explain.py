"""Pruebas de calidad del modelo campeón, Shapley local, What-If y negocio/ROI."""

import numpy as np

from src.business import compute_decile_lift, evaluate_threshold_business
from src.inference import ChurnPredictor


def test_champion_quality_gates_on_holdout():
    predictor = ChurnPredictor()
    t050 = predictor.metadata["test_metrics"]["at_050"]
    assert t050["roc_auc"] >= 0.835, f"ROC-AUC bajo: {t050['roc_auc']}"
    assert t050["average_precision"] >= 0.64, f"AP bajo: {t050['average_precision']}"
    assert t050["brier_score"] <= 0.145, f"Brier alto: {t050['brier_score']}"


def test_decile_lift_top_deciles_strong():
    predictor = ChurnPredictor()
    deciles = predictor.metadata["decile_lift"]
    assert len(deciles) == 10
    assert deciles[0]["decile_lift"] > 2.0
    assert deciles[1]["cum_churn_captured_pct"] >= 50.0
    assert deciles[-1]["cum_churn_captured_pct"] == 100.0


def test_shapley_local_additivity_and_what_if():
    predictor = ChurnPredictor()
    high_risk_customer = {
        "gender": "Female",
        "SeniorCitizen": "0",
        "Partner": "No",
        "Dependents": "No",
        "tenure": 3,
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
        "MonthlyCharges": 95.0,
        "TotalCharges": 285.0,
    }
    res = predictor.predict_one(high_risk_customer, include_explain=True, include_what_if=True)
    assert 0.0 <= res["churn_probability"] <= 1.0
    assert res["risk_tier"] in ("Alto", "Medio", "Bajo")

    exp = res["explanation"]
    contrib_sum = sum(item["contribution"] for item in exp["contributions"])
    reconstructed = exp["base_value"] + contrib_sum
    assert abs(reconstructed - res["churn_probability"]) < 1e-4

    scenarios = res["what_if"]["scenarios"]
    assert len(scenarios) >= 3
    # Ordenados de mayor reducción (delta más negativo) a menor
    deltas = [s["delta_pp"] for s in scenarios]
    assert deltas == sorted(deltas)
    assert scenarios[0]["delta_pp"] < 0


def test_business_roi_math_exactness():
    y_true = np.array([1, 1, 0, 0])
    y_proba = np.array([0.8, 0.3, 0.6, 0.1])
    charges = np.array([100.0, 50.0, 80.0, 40.0])

    # Umbral 0.5 -> pred = [1, 0, 1, 0] -> TP=1 (charge 100), FP=1, FN=1, TN=1
    m = evaluate_threshold_business(
        y_true, y_proba, charges, threshold=0.5, offer_cost=40.0, save_rate=0.5, retention_months=10
    )
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (1, 1, 1, 1)
    assert m["total_cost"] == 80.0
    assert m["saved_revenue"] == 500.0
    assert m["net_benefit"] == 420.0
    assert m["roi_pct"] == 525.0

    lift = compute_decile_lift(y_true, y_proba, charges, n_deciles=2)
    assert lift[0]["churners"] == 1
    assert lift[-1]["cum_churn_captured_pct"] == 100.0
