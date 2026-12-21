"""Validación estadística rigurosa de las 5 hipótesis planteadas en el EDA (Notebook 01)."""

from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import CV_SPLITS, RANDOM_STATE
from src.data import clean_features_df


def _fit_controlled_logit(df: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
    """Ajusta una regresión logística multivariable para obtener odds ratios controlados."""
    cols_num = ["tenure", "MonthlyCharges"]
    cols_cat = ["Contract", "InternetService", "PaymentMethod", "OnlineSecurity", "TechSupport"]
    X = df[cols_num + cols_cat].copy()

    pre = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
                ),
                cols_num,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                cols_cat,
            ),
        ]
    )
    pipe = Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE))])
    pipe.fit(X, y)

    names = list(pipe.named_steps["pre"].get_feature_names_out())
    coefs = pipe.named_steps["clf"].coef_[0]
    odds_ratios = {name: float(np.exp(coef)) for name, coef in zip(names, coefs)}
    return odds_ratios


def _default_gender_ablation(X: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
    """Compara CV estratificado de 5 folds con y sin la variable 'gender'."""
    from src.features import build_preprocessor

    cv = StratifiedKFold(n_splits=CV_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    scoring = {"ap": "average_precision", "roc_auc": "roc_auc"}

    pipe_with = Pipeline(
        [
            ("pre", build_preprocessor(use_engineered_features=True, scale_numeric=True)),
            ("clf", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
        ]
    )
    pipe_without = Pipeline(
        [
            (
                "pre",
                build_preprocessor(
                    use_engineered_features=True, scale_numeric=True, drop_columns=["gender"]
                ),
            ),
            ("clf", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
        ]
    )

    s_with = cross_validate(pipe_with, X, y, cv=cv, scoring=scoring, n_jobs=-1)
    s_without = cross_validate(pipe_without, X, y, cv=cv, scoring=scoring, n_jobs=-1)

    return {
        "ap_with_gender": round(float(s_with["test_ap"].mean()), 4),
        "ap_without_gender": round(float(s_without["test_ap"].mean()), 4),
        "ap_delta": round(
            float(s_without["test_ap"].mean() - s_with["test_ap"].mean()), 4
        ),
        "roc_auc_with_gender": round(float(s_with["test_roc_auc"].mean()), 4),
        "roc_auc_without_gender": round(float(s_without["test_roc_auc"].mean()), 4),
        "roc_auc_delta": round(
            float(s_without["test_roc_auc"].mean() - s_with["test_roc_auc"].mean()), 4
        ),
    }


def _lookup_or(odds_map: Dict[str, float], token: str) -> Optional[float]:
    for key, val in odds_map.items():
        if token in key:
            return round(val, 2)
    return None


def run_hypotheses_analysis(
    raw_df: pd.DataFrame,
    cv_ablation_runner: Optional[Callable[[pd.DataFrame, pd.Series], Dict[str, float]]] = None,
) -> Dict:
    """Ejecuta pruebas descriptivas, estratificadas e inferenciales para H1–H5."""
    X = clean_features_df(raw_df).reset_index(drop=True)
    y = raw_df["Churn"].astype(str).str.strip().map({"No": 0, "Yes": 1}).astype(int).reset_index(drop=True)
    df = X.copy()
    df["y"] = y

    odds_ratios = _fit_controlled_logit(X, y)

    # ── H1: Riesgo en el primer año con independencia del tipo de contrato ──
    h1_rows: List[Dict] = []
    for contract in ["Month-to-month", "One year", "Two year"]:
        sub = df[df["Contract"] == contract]
        early = sub[sub["tenure"] <= 12]
        later = sub[sub["tenure"] > 12]
        r_early = float(early["y"].mean() * 100.0) if len(early) > 0 else 0.0
        r_later = float(later["y"].mean() * 100.0) if len(later) > 0 else 0.0
        ratio = round(r_early / r_later, 2) if r_later > 0 else None
        h1_rows.append(
            {
                "contract": contract,
                "n_first_year": int(len(early)),
                "churn_first_year_pct": round(r_early, 1),
                "n_after_first_year": int(len(later)),
                "churn_after_first_year_pct": round(r_later, 1),
                "risk_ratio": ratio,
            }
        )

    h1_m2m = h1_rows[0]
    h1_1y = h1_rows[1]
    h1_2y = h1_rows[2]
    h1 = {
        "id": "H1",
        "title": "El riesgo se concentra en el primer año independientemente del contrato",
        "status": "Parcialmente confirmada",
        "verdict_tone": "warning",
        "summary": (
            f"En contrato mensual la tasa baja del {h1_m2m['churn_first_year_pct']}% (≤12m) al "
            f"{h1_m2m['churn_after_first_year_pct']}% (>12m; RR {h1_m2m['risk_ratio']}×). "
            f"Sin embargo, en contratos anuales ({h1_1y['churn_first_year_pct']}% vs "
            f"{h1_1y['churn_after_first_year_pct']}%) y bienales ({h1_2y['churn_first_year_pct']}% vs "
            f"{h1_2y['churn_after_first_year_pct']}%) la permanencia contractual protege el primer año."
        ),
        "key_metrics": [
            {"label": "RR Mensual (≤12m vs >12m)", "value": f"{h1_m2m['risk_ratio']}×"},
            {"label": "Anual ≤12m", "value": f"{h1_1y['churn_first_year_pct']}%"},
            {"label": "Bienal ≤12m", "value": f"{h1_2y['churn_first_year_pct']}%"},
        ],
        "table": h1_rows,
    }

    # ── H2: Fibra óptica: precio vs tecnología ──
    bins = [45, 65, 85, 105, 200]
    labels = ["$45–$65", "$65–$85", "$85–$105", ">$105"]
    internet_sub = df[df["InternetService"].isin(["DSL", "Fiber optic"])].copy()
    internet_sub["price_band"] = pd.cut(
        internet_sub["MonthlyCharges"], bins=bins, labels=labels, include_lowest=True
    )

    h2_rows: List[Dict] = []
    for band in labels:
        chunk = internet_sub[internet_sub["price_band"] == band]
        dsl = chunk[chunk["InternetService"] == "DSL"]
        fib = chunk[chunk["InternetService"] == "Fiber optic"]
        h2_rows.append(
            {
                "price_band": band,
                "n_dsl": int(len(dsl)),
                "churn_dsl_pct": round(float(dsl["y"].mean() * 100.0), 1) if len(dsl) > 0 else None,
                "n_fiber": int(len(fib)),
                "churn_fiber_pct": round(float(fib["y"].mean() * 100.0), 1) if len(fib) > 0 else None,
            }
        )
    or_fiber = _lookup_or(odds_ratios, "InternetService_Fiber optic")
    h2 = {
        "id": "H2",
        "title": "El mayor abandono en fibra óptica responde solo al precio",
        "status": "Refutada (efecto propio)",
        "verdict_tone": "danger",
        "summary": (
            f"Incluso igualando el rango de factura mensual ($65–$85), fibra óptica presenta un abandono "
            f"notablemente mayor que DSL. Al controlar simultáneamente por precio, antigüedad, contrato y "
            f"servicios en regresión logística, fibra óptica mantiene un odds ratio de {or_fiber}× frente a DSL."
        ),
        "key_metrics": [
            {"label": "Odds Ratio Fibra vs DSL", "value": f"{or_fiber}×"},
            {
                "label": "Banda $65–$85 Fibra vs DSL",
                "value": f"{h2_rows[1]['churn_fiber_pct']}% vs {h2_rows[1]['churn_dsl_pct']}%",
            },
        ],
        "table": h2_rows,
    }

    # ── H3: Seguridad online y soporte técnico controlando por contrato y antigüedad ──
    m2m_early = df[(df["Contract"] == "Month-to-month") & (df["tenure"] <= 12) & (df["InternetService"] != "No")]
    h3_rows: List[Dict] = []
    for col, label in [("OnlineSecurity", "Seguridad online"), ("TechSupport", "Soporte técnico")]:
        with_svc = m2m_early[m2m_early[col] == "Yes"]
        without_svc = m2m_early[m2m_early[col] == "No"]
        or_val = _lookup_or(odds_ratios, f"{col}_Yes")
        h3_rows.append(
            {
                "service": label,
                "column": col,
                "n_with": int(len(with_svc)),
                "churn_with_pct": round(float(with_svc["y"].mean() * 100.0), 1) if len(with_svc) > 0 else 0.0,
                "n_without": int(len(without_svc)),
                "churn_without_pct": round(float(without_svc["y"].mean() * 100.0), 1) if len(without_svc) > 0 else 0.0,
                "controlled_odds_ratio": or_val,
            }
        )
    h3 = {
        "id": "H3",
        "title": "Seguridad online y soporte técnico reducen riesgo incluso en cohorte crítica",
        "status": "Confirmada (asociación)",
        "verdict_tone": "positive",
        "summary": (
            f"Dentro de clientes mensuales con ≤12 meses e internet, quienes tienen seguridad online abandonan "
            f"un {h3_rows[0]['churn_with_pct']}% vs {h3_rows[0]['churn_without_pct']}% sin ella "
            f"(OR controlado {h3_rows[0]['controlled_odds_ratio']}×). Con soporte técnico: "
            f"{h3_rows[1]['churn_with_pct']}% vs {h3_rows[1]['churn_without_pct']}% "
            f"(OR {h3_rows[1]['controlled_odds_ratio']}×). Asociación predictiva, no causal."
        ),
        "key_metrics": [
            {"label": "OR Seguridad online", "value": f"{h3_rows[0]['controlled_odds_ratio']}×"},
            {"label": "OR Soporte técnico", "value": f"{h3_rows[1]['controlled_odds_ratio']}×"},
        ],
        "table": h3_rows,
    }

    # ── H4: Cheque electrónico vs pagos automáticos controlando por contrato ──
    h4_rows: List[Dict] = []
    for contract in ["Month-to-month", "One year", "Two year"]:
        sub = df[df["Contract"] == contract]
        ec = sub[sub["PaymentMethod"] == "Electronic check"]
        auto = sub[sub["PaymentMethod"].str.contains("automatic", case=False, regex=False)]
        h4_rows.append(
            {
                "contract": contract,
                "n_echeck": int(len(ec)),
                "churn_echeck_pct": round(float(ec["y"].mean() * 100.0), 1) if len(ec) > 0 else 0.0,
                "n_auto": int(len(auto)),
                "churn_auto_pct": round(float(auto["y"].mean() * 100.0), 1) if len(auto) > 0 else 0.0,
                "gap_pp": round(
                    float((ec["y"].mean() - auto["y"].mean()) * 100.0), 1
                )
                if len(ec) > 0 and len(auto) > 0
                else 0.0,
            }
        )
    or_echeck = _lookup_or(odds_ratios, "PaymentMethod_Electronic check")
    h4 = {
        "id": "H4",
        "title": "La brecha del cheque electrónico persiste dentro de cada tipo de contrato",
        "status": "Confirmada",
        "verdict_tone": "positive",
        "summary": (
            f"Cheque electrónico supera a los pagos automáticos en todos los contratos: "
            f"+{h4_rows[0]['gap_pp']} pp en mensual, +{h4_rows[1]['gap_pp']} pp en anual y "
            f"+{h4_rows[2]['gap_pp']} pp en bienal. Tras controlar por el resto de variables, "
            f"mantiene un odds ratio de {or_echeck}× frente a transferencia automática."
        ),
        "key_metrics": [
            {"label": "OR Cheque electrónico", "value": f"{or_echeck}×"},
            {"label": "Brecha en mensual", "value": f"+{h4_rows[0]['gap_pp']} pp"},
            {"label": "Brecha en bienal", "value": f"+{h4_rows[2]['gap_pp']} pp"},
        ],
        "table": h4_rows,
    }

    # ── H5: El género no aporta capacidad predictiva ──
    contingency = pd.crosstab(df["gender"], df["y"])
    chi2_val, p_val, _, _ = chi2_contingency(contingency)
    female_rate = float(df[df["gender"] == "Female"]["y"].mean() * 100.0)
    male_rate = float(df[df["gender"] == "Male"]["y"].mean() * 100.0)

    runner = cv_ablation_runner or _default_gender_ablation
    ablation = runner(X, y)

    h5 = {
        "id": "H5",
        "title": "El género no aporta señal predictiva relevante",
        "status": "Confirmada",
        "verdict_tone": "positive",
        "summary": (
            f"Test chi-cuadrado sin evidencia de asociación (χ² = {chi2_val:.3f}, p = {p_val:.3f}; "
            f"mujeres {female_rate:.1f}% vs hombres {male_rate:.1f}%). En validación cruzada 5-fold, "
            f"eliminar 'gender' cambia Average Precision en {ablation['ap_delta']:+.4f} y "
            f"ROC-AUC en {ablation['roc_auc_delta']:+.4f}."
        ),
        "key_metrics": [
            {"label": "p-valor (χ²)", "value": f"{p_val:.3f}"},
            {"label": "Δ AP sin género", "value": f"{ablation['ap_delta']:+.4f}"},
            {"label": "Δ ROC-AUC sin género", "value": f"{ablation['roc_auc_delta']:+.4f}"},
        ],
        "stats": {
            "chi2": round(float(chi2_val), 4),
            "p_value": round(float(p_val), 4),
            "female_churn_pct": round(female_rate, 2),
            "male_churn_pct": round(male_rate, 2),
            **ablation,
        },
    }

    return {
        "n_customers": int(len(df)),
        "hypotheses": [h1, h2, h3, h4, h5],
        "disclaimer": (
            "Los odds ratios y comparaciones estratificadas reflejan asociaciones estadísticas "
            "observacionales sobre un dataset sintético de IBM; no demuestran causalidad."
        ),
    }
