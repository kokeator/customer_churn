"""Servicio central de inferencia, explicabilidad, portfolio y simulación de ROI."""

import io
import json
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd

from src.business import (
    assign_risk_tier,
    evaluate_threshold_business,
    sweep_thresholds,
)
from src.config import (
    ALL_RAW_FEATURES,
    HYPOTHESES_PATH,
    ID_COLUMN,
    METADATA_PATH,
    MODEL_PATH,
    PORTFOLIO_SCORED_PATH,
    SHAP_BACKGROUND_PATH,
)
from src.data import clean_features_df
from src.explain import LocalShapleyExplainer, compute_what_if_scenarios


class ChurnPredictor:
    """Carga una sola vez los artefactos entrenados y sirve predicciones y analítica."""

    def __init__(self):
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"No se encontró el modelo entrenado en {MODEL_PATH}. "
                "Ejecuta primero: python -m src.train"
            )
        self.pipeline = joblib.load(MODEL_PATH)
        self.metadata: Dict[str, Any] = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
        self.background_records: List[Dict[str, Any]] = json.loads(
            SHAP_BACKGROUND_PATH.read_text(encoding="utf-8")
        )
        self.portfolio: List[Dict[str, Any]] = json.loads(
            PORTFOLIO_SCORED_PATH.read_text(encoding="utf-8")
        )
        self.hypotheses: Dict[str, Any] = (
            json.loads(HYPOTHESES_PATH.read_text(encoding="utf-8"))
            if HYPOTHESES_PATH.exists()
            else {"hypotheses": []}
        )

        self.explainer = LocalShapleyExplainer(
            self.pipeline, pd.DataFrame(self.background_records)
        )

        self._port_y = np.array([r["actual_churn"] for r in self.portfolio], dtype=int)
        self._port_proba = np.array([r["churn_probability"] for r in self.portfolio], dtype=float)
        self._port_charges = np.array([r["MonthlyCharges"] for r in self.portfolio], dtype=float)

        thr = self.metadata.get("thresholds", {})
        self.high_threshold = float(thr.get("high_risk_tier", 0.50))
        self.medium_threshold = float(thr.get("medium_risk_tier", 0.25))

    def get_health(self) -> Dict[str, Any]:
        return {
            "status": "ok",
            "model_version": self.metadata.get("model_version", "1.0.0"),
            "champion_model": self.metadata.get("champion_model"),
            "is_calibrated": self.metadata.get("is_calibrated", False),
            "portfolio_size": len(self.portfolio),
            "trained_at": self.metadata.get("trained_at"),
        }

    def get_overview(self) -> Dict[str, Any]:
        ds = self.metadata["dataset"]
        t050 = self.metadata["test_metrics"]["at_050"]
        deciles = self.metadata["decile_lift"]
        # Muestra compacta de 450 puntos representativos para scatter Riesgo vs Ingreso
        step = max(1, len(self.portfolio) // 450)
        scatter_points = [
            {
                "customerID": r["customerID"],
                "tenure": r["tenure"],
                "MonthlyCharges": r["MonthlyCharges"],
                "Contract": r["Contract"],
                "InternetService": r["InternetService"],
                "PaymentMethod": r["PaymentMethod"],
                "churn_probability_pct": r["churn_probability_pct"],
                "risk_tier": r["risk_tier"],
                "monthly_revenue_at_risk": r["monthly_revenue_at_risk"],
                "actual_churn": r["actual_churn"],
            }
            for r in self.portfolio[::step]
        ]
        # Añadimos los 15 de mayor riesgo si no estuvieran
        top_ids = {p["customerID"] for p in scatter_points}
        for r in self.portfolio[:15]:
            if r["customerID"] not in top_ids:
                scatter_points.append(
                    {
                        "customerID": r["customerID"],
                        "tenure": r["tenure"],
                        "MonthlyCharges": r["MonthlyCharges"],
                        "Contract": r["Contract"],
                        "InternetService": r["InternetService"],
                        "PaymentMethod": r["PaymentMethod"],
                        "churn_probability_pct": r["churn_probability_pct"],
                        "risk_tier": r["risk_tier"],
                        "monthly_revenue_at_risk": r["monthly_revenue_at_risk"],
                        "actual_churn": r["actual_churn"],
                    }
                )

        return {
            "champion_model": self.metadata["champion_model"],
            "dataset": ds,
            "headline_metrics": {
                "roc_auc": t050["roc_auc"],
                "average_precision": t050["average_precision"],
                "brier_score": t050["brier_score"],
                "top_decile_lift": deciles[0]["decile_lift"],
                "top_20_capture_pct": deciles[1]["cum_churn_captured_pct"],
            },
            "thresholds": self.metadata["thresholds"],
            "segments": self.metadata["segments"],
            "decile_lift": deciles,
            "scatter_points": scatter_points,
        }

    def get_model_metrics(self) -> Dict[str, Any]:
        return {
            "champion_model": self.metadata["champion_model"],
            "is_calibrated": self.metadata["is_calibrated"],
            "champion_params": self.metadata.get("champion_params", {}),
            "thresholds": self.metadata["thresholds"],
            "cv_results": self.metadata["cv_results"],
            "test_metrics": self.metadata["test_metrics"],
            "curves": self.metadata["curves"],
            "decile_lift": self.metadata["decile_lift"],
            "permutation_importance": self.metadata["permutation_importance"],
        }

    def get_hypotheses(self) -> Dict[str, Any]:
        return self.hypotheses

    def get_portfolio(
        self,
        risk_tier: Optional[str] = None,
        contract: Optional[str] = None,
        internet: Optional[str] = None,
        search: Optional[str] = None,
        limit: int = 100,
    ) -> Dict[str, Any]:
        items = self.portfolio
        if risk_tier and risk_tier != "Todos":
            items = [r for r in items if r["risk_tier"] == risk_tier]
        if contract and contract != "Todos":
            items = [r for r in items if r["Contract"] == contract]
        if internet and internet != "Todos":
            items = [r for r in items if r["InternetService"] == internet]
        if search:
            q = search.strip().lower()
            items = [r for r in items if q in r["customerID"].lower()]
        total_filtered = len(items)
        return {
            "total": len(self.portfolio),
            "filtered": total_filtered,
            "items": items[: max(1, min(limit, len(self.portfolio)))],
        }

    def get_sample_csv(self, n_rows: int = 500) -> str:
        """Exporta un CSV válido con clientes del conjunto holdout para probar batch scoring."""
        cols = [ID_COLUMN] + ALL_RAW_FEATURES
        subset = self.portfolio[: min(n_rows, len(self.portfolio))]
        df = pd.DataFrame([{c: row.get(c) for c in cols} for row in subset])
        buf = io.StringIO()
        df.to_csv(buf, index=False)
        return buf.getvalue()

    def predict_one(
        self,
        customer_dict: Dict[str, Any],
        include_explain: bool = True,
        include_what_if: bool = True,
    ) -> Dict[str, Any]:
        row_df = clean_features_df(pd.DataFrame([customer_dict]))[ALL_RAW_FEATURES]
        prob = float(self.pipeline.predict_proba(row_df)[0, 1])
        monthly = float(row_df.iloc[0]["MonthlyCharges"])
        tier = assign_risk_tier(prob, self.high_threshold, self.medium_threshold)

        result: Dict[str, Any] = {
            "churn_probability": round(prob, 6),
            "churn_probability_pct": round(prob * 100.0, 2),
            "risk_tier": tier,
            "monthly_revenue_at_risk": round(monthly * prob, 2),
            "annual_revenue_at_risk": round(monthly * 12.0 * prob, 2),
            "thresholds": {
                "high": self.high_threshold,
                "medium": self.medium_threshold,
                "business_optimal_oof": self.metadata["thresholds"]["business_optimal_oof"],
            },
        }
        if include_explain:
            result["explanation"] = self.explainer.explain(customer_dict, predicted_proba=prob)
        if include_what_if:
            result["what_if"] = compute_what_if_scenarios(
                self.pipeline,
                customer_dict,
                base_prob=prob,
                high_threshold=self.high_threshold,
                medium_threshold=self.medium_threshold,
            )
        return result

    def predict_batch(self, df: pd.DataFrame, max_rows_returned: int = 500) -> Dict[str, Any]:
        if len(df) == 0:
            raise ValueError("El archivo CSV o lista está vacío.")

        if ID_COLUMN in df.columns:
            raw_ids = df[ID_COLUMN].tolist()
            ids = [
                f"CUST-{i + 1:04d}" if pd.isna(v) or not str(v).strip() else str(v).strip()
                for i, v in enumerate(raw_ids)
            ]
        else:
            ids = [f"CUST-{i + 1:04d}" for i in range(len(df))]
        cleaned = clean_features_df(df, require_all_columns=True)[ALL_RAW_FEATURES]
        probs = self.pipeline.predict_proba(cleaned)[:, 1]
        charges = cleaned["MonthlyCharges"].to_numpy(dtype=np.float64)

        records = []
        tier_counts = {"Alto": 0, "Medio": 0, "Bajo": 0}
        for i in range(len(cleaned)):
            p = float(probs[i])
            tier = assign_risk_tier(p, self.high_threshold, self.medium_threshold)
            tier_counts[tier] += 1
            raw_row = cleaned.iloc[i].to_dict()
            records.append(
                {
                    "customerID": ids[i],
                    **{
                        k: (float(v) if k in ("tenure", "MonthlyCharges", "TotalCharges") else str(v))
                        for k, v in raw_row.items()
                    },
                    "churn_probability": round(p, 4),
                    "churn_probability_pct": round(p * 100.0, 2),
                    "risk_tier": tier,
                    "monthly_revenue_at_risk": round(charges[i] * p, 2),
                }
            )

        records.sort(key=lambda r: r["churn_probability"], reverse=True)
        out_df = pd.DataFrame(records)
        csv_buf = io.StringIO()
        out_df.to_csv(csv_buf, index=False)

        return {
            "total_customers": len(records),
            "avg_probability_pct": round(float(probs.mean() * 100.0), 2),
            "risk_tier_counts": tier_counts,
            "total_monthly_revenue_at_risk": round(float((charges * probs).sum()), 2),
            "results": records[:max_rows_returned],
            "csv_content": csv_buf.getvalue(),
        }

    def simulate_roi(
        self,
        threshold: float,
        offer_cost: float,
        save_rate: float,
        retention_months: int,
    ) -> Dict[str, Any]:
        """Simula impacto financiero y matriz de confusión sobre el holdout test (n=1,409)."""
        current = evaluate_threshold_business(
            y_true=self._port_y,
            y_proba=self._port_proba,
            monthly_charges=self._port_charges,
            threshold=threshold,
            offer_cost=offer_cost,
            save_rate=save_rate,
            retention_months=retention_months,
        )
        curve = sweep_thresholds(
            y_true=self._port_y,
            y_proba=self._port_proba,
            monthly_charges=self._port_charges,
            offer_cost=offer_cost,
            save_rate=save_rate,
            retention_months=retention_months,
        )
        best_curve_point = max(curve, key=lambda r: (r["net_benefit"], r["f1"]))

        return {
            "portfolio_size": len(self._port_y),
            "portfolio_churners": int(self._port_y.sum()),
            "oof_optimal_threshold": self.metadata["thresholds"]["business_optimal_oof"],
            "f1_optimal_threshold": self.metadata["thresholds"]["f1_optimal_oof"],
            "best_test_curve_threshold": best_curve_point["threshold"],
            "current": current,
            "curve": curve,
            "note": (
                "Simulación calculada sobre el conjunto holdout de evaluación (n = "
                f"{len(self._port_y)} clientes no vistos en entrenamiento). "
                "El umbral recomendado oficial se selecciona exclusivamente en validación OOF."
            ),
        }
