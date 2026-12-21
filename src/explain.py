"""Explicabilidad global (permutation importance), local (Shapley exacto) y simulador What-If."""

from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from src.business import assign_risk_tier
from src.config import ALL_RAW_FEATURES, FEATURE_LABELS_ES, RANDOM_STATE, format_value_es
from src.data import clean_features_df


def compute_global_permutation_importance(
    pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    n_repeats: int = 15,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Calcula permutation importance sobre las 19 variables originales con Average Precision."""
    perm = permutation_importance(
        pipeline,
        X_test,
        y_test,
        scoring="average_precision",
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=-1,
    )
    df = pd.DataFrame(
        {
            "feature": list(X_test.columns),
            "label_es": [FEATURE_LABELS_ES.get(c, c) for c in X_test.columns],
            "importance_mean": perm.importances_mean,
            "importance_std": perm.importances_std,
        }
    ).sort_values("importance_mean", ascending=False).reset_index(drop=True)
    return df


class LocalShapleyExplainer:
    """Atribución Shapley determinista por permutación emparejada sobre variables originales.

    Garantiza aditividad exacta: base_value + sum(contributions) == predicted_proba,
    evaluando todas las coaliciones en una sola llamada vectorizada a predict_proba.
    """

    def __init__(self, pipeline, background_df: pd.DataFrame, seed: int = RANDOM_STATE):
        self.pipeline = pipeline
        self.features = list(ALL_RAW_FEATURES)
        self.background_df = clean_features_df(background_df)[self.features].reset_index(drop=True)
        self.n_bg = len(self.background_df)
        self.n_feat = len(self.features)

        rng = np.random.default_rng(seed)
        self.permutations = [rng.permutation(self.n_feat) for _ in range(self.n_bg)]

        bg_probs = self.pipeline.predict_proba(self.background_df)[:, 1]
        self.base_value = float(np.mean(bg_probs))
        self._bg_probs = bg_probs.astype(np.float64)

        # Cache numpy object arrays of background columns for ultra-fast assembly
        self._bg_values = {col: self.background_df[col].to_numpy() for col in self.features}

    def explain(self, customer_dict: Dict, predicted_proba: float = None) -> Dict:
        """Calcula las contribuciones Shapley exactas (en probabilidad y pp) para un cliente."""
        row_df = clean_features_df(pd.DataFrame([customer_dict]))[self.features]
        row_vals = {col: row_df.iloc[0][col] for col in self.features}

        # Construimos N_bg * N_feat filas (los pasos 1..K tras sustituir cada variable en orden)
        total_rows = self.n_bg * self.n_feat
        batch_data = {}
        for col in self.features:
            if col in ("tenure", "MonthlyCharges", "TotalCharges"):
                batch_data[col] = np.empty(total_rows, dtype=np.float64)
            else:
                batch_data[col] = np.empty(total_rows, dtype=object)

        for i in range(self.n_bg):
            perm = self.permutations[i]
            offset = i * self.n_feat
            # Empezamos desde la fila background i
            cur_vals = {col: self._bg_values[col][i] for col in self.features}
            for step, feat_idx in enumerate(perm):
                feat_name = self.features[feat_idx]
                cur_vals[feat_name] = row_vals[feat_name]
                pos = offset + step
                for col in self.features:
                    batch_data[col][pos] = cur_vals[col]

        batch_df = pd.DataFrame(batch_data, columns=self.features)
        preds = self.pipeline.predict_proba(batch_df)[:, 1].astype(np.float64)

        if predicted_proba is None:
            predicted_proba = float(self.pipeline.predict_proba(row_df)[0, 1])

        contribs = np.zeros(self.n_feat, dtype=np.float64)
        for i in range(self.n_bg):
            perm = self.permutations[i]
            offset = i * self.n_feat
            prev_p = self._bg_probs[i]
            for step, feat_idx in enumerate(perm):
                cur_p = preds[offset + step]
                contribs[feat_idx] += cur_p - prev_p
                prev_p = cur_p

        contribs /= float(self.n_bg)

        items = []
        for idx, col in enumerate(self.features):
            val = row_vals[col]
            c = float(contribs[idx])
            items.append(
                {
                    "feature": col,
                    "label_es": FEATURE_LABELS_ES.get(col, col),
                    "raw_value": float(val) if col in ("tenure", "MonthlyCharges", "TotalCharges") else str(val),
                    "value_es": format_value_es(col, val),
                    "contribution": round(c, 6),
                    "contribution_pp": round(c * 100.0, 2),
                    "direction": "risk" if c >= 0 else "protect",
                }
            )

        items.sort(key=lambda x: abs(x["contribution"]), reverse=True)
        reconstructed = self.base_value + float(contribs.sum())

        return {
            "base_value": round(self.base_value, 6),
            "base_value_pct": round(self.base_value * 100.0, 2),
            "predicted_proba": round(float(predicted_proba), 6),
            "additivity_error": float(abs(reconstructed - float(predicted_proba))),
            "contributions": items,
        }


def compute_what_if_scenarios(
    pipeline,
    customer_dict: Dict,
    base_prob: float,
    high_threshold: float = 0.50,
    medium_threshold: float = 0.25,
) -> Dict:
    """Evalúa hasta 8 palancas accionables de retención en una sola llamada batched."""
    base_row = clean_features_df(pd.DataFrame([customer_dict]))[ALL_RAW_FEATURES].iloc[0].to_dict()
    candidates: List[Dict] = []

    def add_scenario(scenario_id: str, title: str, description: str, changes: Dict):
        # Solo añadimos escenarios que realmente cambien algo
        if all(str(base_row.get(k)) == str(v) for k, v in changes.items()):
            return
        modified = dict(base_row)
        modified.update(changes)
        candidates.append(
            {
                "id": scenario_id,
                "title": title,
                "description": description,
                "modified_fields": changes,
                "row": modified,
            }
        )

    contract = base_row["Contract"]
    internet = base_row["InternetService"]
    payment = base_row["PaymentMethod"]
    monthly = float(base_row["MonthlyCharges"])

    # Palancas contractuales
    if contract == "Month-to-month":
        add_scenario(
            "contract_1y",
            "Migración a contrato anual (1 año)",
            "Ofrecer incentivo de fidelización para comprometer 12 meses de permanencia.",
            {"Contract": "One year"},
        )
        add_scenario(
            "contract_2y",
            "Migración a contrato bienal (2 años)",
            "Compromiso a 24 meses con tarifa bloqueada o beneficio de lealtad.",
            {"Contract": "Two year"},
        )
    elif contract == "One year":
        add_scenario(
            "contract_2y",
            "Ampliación a contrato bienal (2 años)",
            "Extender el compromiso anual actual a un plan de 24 meses.",
            {"Contract": "Two year"},
        )

    # Método de pago automático
    if "automatic" not in str(payment).lower():
        add_scenario(
            "auto_bank",
            "Domiciliación bancaria automática",
            "Sustituir pago manual por transferencia automática sin fricción.",
            {"PaymentMethod": "Bank transfer (automatic)"},
        )

    # Servicios de protección (solo aplicables con internet)
    if internet != "No":
        if base_row["TechSupport"] != "Yes":
            add_scenario(
                "add_tech_support",
                "Añadir soporte técnico",
                "Incluir asistencia prioritaria (3 meses bonificados o en paquete).",
                {"TechSupport": "Yes"},
            )
        if base_row["OnlineSecurity"] != "Yes":
            add_scenario(
                "add_online_security",
                "Añadir seguridad online",
                "Incorporar protección frente a amenazas en la conexión actual.",
                {"OnlineSecurity": "Yes"},
            )
        if base_row["TechSupport"] != "Yes" or base_row["OnlineSecurity"] != "Yes":
            add_scenario(
                "add_protection_bundle",
                "Pack Seguridad + Soporte técnico",
                "Combinar ambos servicios de protección en un solo paquete de valor.",
                {"OnlineSecurity": "Yes", "TechSupport": "Yes"},
            )

    # Descuento comercial 15%
    if monthly > 25.0:
        discounted = round(max(18.0, monthly * 0.85), 2)
        add_scenario(
            "discount_15",
            "Descuento comercial del 15%",
            f"Ajustar la cuota mensual de ${monthly:.2f} a ${discounted:.2f} (-15%).",
            {"MonthlyCharges": discounted},
        )

    # Paquete combinado de retención
    combo_changes = {}
    if contract != "One year" and contract != "Two year":
        combo_changes["Contract"] = "One year"
    if "automatic" not in str(payment).lower():
        combo_changes["PaymentMethod"] = "Bank transfer (automatic)"
    if internet != "No":
        if base_row["OnlineSecurity"] != "Yes":
            combo_changes["OnlineSecurity"] = "Yes"
        if base_row["TechSupport"] != "Yes":
            combo_changes["TechSupport"] = "Yes"
    if len(combo_changes) >= 2:
        add_scenario(
            "combined_package",
            "Plan integral de retención",
            "Combinar contrato anual, pago automático y servicios de protección.",
            combo_changes,
        )

    if not candidates:
        return {
            "scenarios": [],
            "disclaimer": (
                "Estas simulaciones muestran cambios en el riesgo estimado por el modelo bajo "
                "perfiles contrafactuales; no garantizan un efecto causal real."
            ),
        }

    batch_df = clean_features_df(pd.DataFrame([c["row"] for c in candidates]))[ALL_RAW_FEATURES]
    probs = pipeline.predict_proba(batch_df)[:, 1]

    results = []
    for cand, new_p in zip(candidates, probs):
        new_prob = float(new_p)
        delta_pp = round((new_prob - base_prob) * 100.0, 2)
        results.append(
            {
                "id": cand["id"],
                "title": cand["title"],
                "description": cand["description"],
                "modified_fields": cand["modified_fields"],
                "new_probability": round(new_prob, 6),
                "new_probability_pct": round(new_prob * 100.0, 2),
                "delta_pp": delta_pp,
                "new_risk_tier": assign_risk_tier(new_prob, high_threshold, medium_threshold),
            }
        )

    results.sort(key=lambda r: r["delta_pp"])
    return {
        "scenarios": results[:8],
        "disclaimer": (
            "Estas simulaciones reflejan variaciones en la probabilidad predicha según patrones "
            "históricos observacionales; no constituyen evidencia causal del éxito de una campaña."
        ),
    }
