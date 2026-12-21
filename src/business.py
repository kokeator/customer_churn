"""Cálculos de negocio, optimización de umbral por ROI y análisis Lift por deciles."""

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score

from src.config import DEFAULT_OFFER_COST, DEFAULT_RETENTION_MONTHS, DEFAULT_SAVE_RATE


def assign_risk_tier(
    prob: float,
    high_threshold: float = 0.50,
    medium_threshold: float = 0.25,
) -> str:
    """Clasifica una probabilidad de abandono en Alto, Medio o Bajo."""
    if prob >= high_threshold:
        return "Alto"
    if prob >= medium_threshold:
        return "Medio"
    return "Bajo"


def evaluate_threshold_business(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    monthly_charges: np.ndarray,
    threshold: float,
    offer_cost: float = DEFAULT_OFFER_COST,
    save_rate: float = DEFAULT_SAVE_RATE,
    retention_months: int = DEFAULT_RETENTION_MONTHS,
) -> Dict:
    """Evalúa matriz de confusión, métricas de clasificación y ROI para un umbral dado."""
    y_true = np.asarray(y_true, dtype=int)
    y_proba = np.asarray(y_proba, dtype=np.float64)
    charges = np.asarray(monthly_charges, dtype=np.float64)

    pred = (y_proba >= threshold).astype(int)
    tp_mask = (pred == 1) & (y_true == 1)
    fp_mask = (pred == 1) & (y_true == 0)
    fn_mask = (pred == 0) & (y_true == 1)
    tn_mask = (pred == 0) & (y_true == 0)

    tp = int(tp_mask.sum())
    fp = int(fp_mask.sum())
    fn = int(fn_mask.sum())
    tn = int(tn_mask.sum())
    flagged = tp + fp
    total_n = len(y_true)

    precision = float(tp / flagged) if flagged > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float(2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    total_cost = float(flagged * offer_cost)
    saved_revenue = float((charges[tp_mask] * retention_months * save_rate).sum())
    missed_revenue = float((charges[fn_mask] * retention_months * save_rate).sum())
    net_benefit = float(saved_revenue - total_cost)
    roi_pct = float((net_benefit / total_cost) * 100.0) if total_cost > 0 else 0.0

    return {
        "threshold": round(float(threshold), 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "flagged_count": flagged,
        "flagged_pct": round((flagged / total_n) * 100.0, 2) if total_n > 0 else 0.0,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "total_cost": round(total_cost, 2),
        "saved_revenue": round(saved_revenue, 2),
        "missed_revenue": round(missed_revenue, 2),
        "net_benefit": round(net_benefit, 2),
        "roi_pct": round(roi_pct, 2),
    }


def sweep_thresholds(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    monthly_charges: np.ndarray,
    thresholds: Optional[np.ndarray] = None,
    offer_cost: float = DEFAULT_OFFER_COST,
    save_rate: float = DEFAULT_SAVE_RATE,
    retention_months: int = DEFAULT_RETENTION_MONTHS,
) -> List[Dict]:
    """Barrido de umbrales (0.05..0.90 paso 0.025) devolviendo métricas e impacto ROI."""
    if thresholds is None:
        thresholds = np.arange(0.05, 0.901, 0.025)
    return [
        evaluate_threshold_business(
            y_true=y_true,
            y_proba=y_proba,
            monthly_charges=monthly_charges,
            threshold=float(t),
            offer_cost=offer_cost,
            save_rate=save_rate,
            retention_months=retention_months,
        )
        for t in thresholds
    ]


def select_optimal_thresholds(
    y_oof: np.ndarray,
    proba_oof: np.ndarray,
    monthly_charges_oof: np.ndarray,
    offer_cost: float = DEFAULT_OFFER_COST,
    save_rate: float = DEFAULT_SAVE_RATE,
    retention_months: int = DEFAULT_RETENTION_MONTHS,
) -> Dict:
    """Selecciona umbrales óptimos estrictamente sobre predicciones OOF de entrenamiento."""
    sweep = sweep_thresholds(
        y_true=y_oof,
        y_proba=proba_oof,
        monthly_charges=monthly_charges_oof,
        offer_cost=offer_cost,
        save_rate=save_rate,
        retention_months=retention_months,
    )
    best_f1_row = max(sweep, key=lambda r: (r["f1"], r["recall"]))
    best_biz_row = max(sweep, key=lambda r: (r["net_benefit"], r["f1"]))

    return {
        "f1_threshold": round(float(best_f1_row["threshold"]), 3),
        "business_threshold": round(float(best_biz_row["threshold"]), 3),
        "oof_f1_metrics": best_f1_row,
        "oof_business_metrics": best_biz_row,
        "oof_sweep": sweep,
    }


def compute_decile_lift(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    monthly_charges: np.ndarray,
    n_deciles: int = 10,
) -> List[Dict]:
    """Calcula la tabla Lift y ganancia acumulada en deciles ordenados por riesgo."""
    df = pd.DataFrame(
        {
            "y_true": np.asarray(y_true, dtype=int),
            "y_proba": np.asarray(y_proba, dtype=np.float64),
            "monthly_charges": np.asarray(monthly_charges, dtype=np.float64),
        }
    ).sort_values("y_proba", ascending=False).reset_index(drop=True)

    total_n = len(df)
    total_churners = max(int(df["y_true"].sum()), 1)
    baseline_rate = float(df["y_true"].mean()) if total_n > 0 else 0.0

    # División en deciles balanceados por posición (evita colisiones en empates)
    indices = np.array_split(np.arange(total_n), n_deciles)

    cum_customers = 0
    cum_churners = 0
    rows: List[Dict] = []

    for decile_idx, idx_arr in enumerate(indices, start=1):
        chunk = df.iloc[idx_arr]
        n = len(chunk)
        churners = int(chunk["y_true"].sum())
        churn_rate = float(churners / n) if n > 0 else 0.0
        decile_lift = float(churn_rate / baseline_rate) if baseline_rate > 0 else 0.0

        cum_customers += n
        cum_churners += churners
        cum_pop_pct = (cum_customers / total_n) * 100.0 if total_n > 0 else 0.0
        cum_capture_pct = (cum_churners / total_churners) * 100.0
        cum_lift = (cum_churners / cum_customers) / baseline_rate if baseline_rate > 0 else 0.0

        rows.append(
            {
                "decile": decile_idx,
                "label": f"D{decile_idx}",
                "customers": n,
                "churners": churners,
                "churn_rate_pct": round(churn_rate * 100.0, 2),
                "avg_probability_pct": round(float(chunk["y_proba"].mean()) * 100.0, 2),
                "min_probability_pct": round(float(chunk["y_proba"].min()) * 100.0, 2),
                "decile_lift": round(decile_lift, 2),
                "cum_population_pct": round(cum_pop_pct, 1),
                "cum_churn_captured_pct": round(cum_capture_pct, 2),
                "cum_lift": round(cum_lift, 2),
                "monthly_revenue_at_risk": round(
                    float((chunk["monthly_charges"] * chunk["y_proba"]).sum()), 2
                ),
            }
        )

    return rows


def check_monotone_scores(y_true: np.ndarray, y_proba: np.ndarray) -> Tuple[float, float]:
    """Devuelve precisión y recall al umbral 0.50 como utilidad auxiliar."""
    pred = (np.asarray(y_proba) >= 0.5).astype(int)
    return (
        float(precision_score(y_true, pred, zero_division=0)),
        float(recall_score(y_true, pred, zero_division=0)),
    )


def best_f1_from_scores(y_true: np.ndarray, y_proba: np.ndarray) -> Tuple[float, float]:
    """Devuelve el mejor umbral y F1 sobre el array proporcionado."""
    best_t, best_f = 0.5, 0.0
    for t in np.arange(0.10, 0.85, 0.01):
        score = f1_score(y_true, (y_proba >= t).astype(int), zero_division=0)
        if score > best_f:
            best_f = score
            best_t = float(t)
    return best_t, float(best_f)
