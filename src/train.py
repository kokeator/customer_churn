"""Entrenamiento reproducible, benchmark multi-modelo, calibración y exportación de artefactos.

Uso:
    python -m src.train
"""

import json
import os
import time
import warnings
from typing import Any, Dict, List, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.business import (
    assign_risk_tier,
    compute_decile_lift,
    evaluate_threshold_business,
    select_optimal_thresholds,
)
from src.config import (
    ALL_RAW_FEATURES,
    CV_SPLITS,
    DEFAULT_OFFER_COST,
    DEFAULT_RETENTION_MONTHS,
    DEFAULT_SAVE_RATE,
    HYPOTHESES_PATH,
    METADATA_PATH,
    MODEL_PATH,
    MODELS_DIR,
    PORTFOLIO_SCORED_PATH,
    RANDOM_STATE,
    REPORTS_DIR,
    SHAP_BACKGROUND_PATH,
    TEST_SIZE,
)
from src.data import load_raw_dataset, prepare_train_test
from src.explain import compute_global_permutation_importance
from src.features import build_preprocessor
from src.hypotheses import run_hypotheses_analysis

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


def _compute_ece(y_true: np.ndarray, y_proba: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE) sobre bins uniformes en [0, 1]."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_proba = np.asarray(y_proba, dtype=np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for lo, hi in zip(bins[:-1], bins[1:]):
        if hi == 1.0:
            mask = (y_proba >= lo) & (y_proba <= hi)
        else:
            mask = (y_proba >= lo) & (y_proba < hi)
        if mask.any():
            ece += (mask.sum() / n) * abs(y_true[mask].mean() - y_proba[mask].mean())
    return float(ece)


def _downsample_xy(x: np.ndarray, y: np.ndarray, max_points: int = 140) -> List[Dict[str, float]]:
    if len(x) <= max_points:
        idx = np.arange(len(x))
    else:
        idx = np.unique(np.linspace(0, len(x) - 1, max_points, dtype=int))
    return [{"x": round(float(x[i]), 4), "y": round(float(y[i]), 4)} for i in idx]


def _evaluate_cv(estimator, X_train: pd.DataFrame, y_train: pd.Series, cv) -> Dict[str, float]:
    scoring = {
        "average_precision": "average_precision",
        "roc_auc": "roc_auc",
        "f1": "f1",
        "precision": "precision",
        "recall": "recall",
        "neg_brier": "neg_brier_score",
    }
    scores = cross_validate(
        estimator,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
        return_train_score=False,
    )
    return {
        "ap_mean": round(float(scores["test_average_precision"].mean()), 4),
        "ap_std": round(float(scores["test_average_precision"].std()), 4),
        "roc_auc_mean": round(float(scores["test_roc_auc"].mean()), 4),
        "roc_auc_std": round(float(scores["test_roc_auc"].std()), 4),
        "f1_mean": round(float(scores["test_f1"].mean()), 4),
        "precision_mean": round(float(scores["test_precision"].mean()), 4),
        "recall_mean": round(float(scores["test_recall"].mean()), 4),
        "brier_mean": round(float(-scores["test_neg_brier"].mean()), 4),
    }


def _tune_model(
    name: str,
    pipeline: Pipeline,
    param_grid: Dict[str, List[Any]],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv,
) -> Tuple[Pipeline, Dict[str, Any]]:
    search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring="average_precision",
        cv=cv,
        n_jobs=-1,
        refit=True,
    )
    search.fit(X_train, y_train)
    print(f"  [Tuning] {name}: mejor AP CV={search.best_score_:.4f} | params={search.best_params_}", flush=True)
    return search.best_estimator_, search.best_params_


def _segment_breakdown(raw_df: pd.DataFrame) -> Dict[str, List[Dict]]:
    """Genera tasas de abandono agregadas por segmento sobre el dataset completo."""
    df = raw_df.copy()
    df["y"] = df["Churn"].astype(str).str.strip().map({"No": 0, "Yes": 1}).astype(int)
    df["tenure_num"] = pd.to_numeric(df["tenure"], errors="coerce").fillna(0)
    df["tenure_band"] = pd.cut(
        df["tenure_num"],
        bins=[-1, 12, 24, 48, 72],
        labels=["0–12 meses", "13–24 meses", "25–48 meses", "49–72 meses"],
    ).astype(str)

    segments = {}
    for col, label in [
        ("Contract", "contract"),
        ("InternetService", "internet_service"),
        ("PaymentMethod", "payment_method"),
        ("tenure_band", "tenure_band"),
    ]:
        rows = []
        grp = (
            df.groupby(col, observed=True)["y"]
            .agg(customers="size", churners="sum", churn_rate="mean")
            .reset_index()
        )
        if col != "tenure_band":
            grp = grp.sort_values("churn_rate", ascending=False)
        else:
            order = {"0–12 meses": 0, "13–24 meses": 1, "25–48 meses": 2, "49–72 meses": 3}
            grp["_ord"] = grp[col].map(order).fillna(99)
            grp = grp.sort_values("_ord").drop(columns=["_ord"])

        for _, r in grp.iterrows():
            rows.append(
                {
                    "segment": str(r[col]),
                    "customers": int(r["customers"]),
                    "churners": int(r["churners"]),
                    "churn_rate_pct": round(float(r["churn_rate"] * 100.0), 2),
                }
            )
        segments[label] = rows
    return segments


def _metrics_at_threshold(y_true: np.ndarray, y_proba: np.ndarray, threshold: float) -> Dict[str, float]:
    pred = (y_proba >= threshold).astype(int)
    return {
        "threshold": round(float(threshold), 3),
        "accuracy": round(float(accuracy_score(y_true, pred)), 4),
        "precision": round(float(precision_score(y_true, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_proba)), 4),
        "average_precision": round(float(average_precision_score(y_true, y_proba)), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_proba)), 4),
        "ece": round(_compute_ece(y_true, y_proba), 4),
    }


def main() -> None:
    t0 = time.time()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("1. Cargando y preparando dataset IBM Telco Customer Churn...", flush=True)
    raw_df = load_raw_dataset()
    X_train, X_test, y_train, y_test, ids_train, ids_test = prepare_train_test(raw_df)
    print(
        f"   Train: {len(X_train)} ({y_train.mean():.2%} churn) | "
        f"Test holdout: {len(X_test)} ({y_test.mean():.2%} churn)",
        flush=True,
    )

    cv = StratifiedKFold(n_splits=CV_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    print("2. Ejecutando tuning ligero y benchmark en validación cruzada 5-fold (solo X_train)...", flush=True)

    # 1. Dummy baseline
    dummy_pipe = Pipeline(
        [
            ("pre", build_preprocessor(use_engineered_features=False, scale_numeric=True)),
            ("clf", DummyClassifier(strategy="prior")),
        ]
    )

    # 2. Logistic Regression (Raw features, no penalty kwarg deprecated in sklearn >=1.8)
    lr_raw_base = Pipeline(
        [
            ("pre", build_preprocessor(use_engineered_features=False, scale_numeric=True)),
            ("clf", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
        ]
    )
    lr_raw_best, lr_raw_params = _tune_model(
        "Regresión Logística (Raw)",
        lr_raw_base,
        {"clf__C": [0.05, 0.1, 0.3, 1.0, 3.0]},
        X_train,
        y_train,
        cv,
    )

    # 3. Logistic Regression (Feature Engineering)
    lr_fe_base = Pipeline(
        [
            ("pre", build_preprocessor(use_engineered_features=True, scale_numeric=True)),
            ("clf", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
        ]
    )
    lr_fe_best, lr_fe_params = _tune_model(
        "Regresión Logística (Feature Eng.)",
        lr_fe_base,
        {"clf__C": [0.03, 0.08, 0.15, 0.3, 1.0]},
        X_train,
        y_train,
        cv,
    )

    # 4. Random Forest (Tuned) — n_jobs=1 evita contención dentro de GridSearchCV(n_jobs=-1)
    rf_base = Pipeline(
        [
            ("pre", build_preprocessor(use_engineered_features=True, scale_numeric=False)),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=350, random_state=RANDOM_STATE, n_jobs=1
                ),
            ),
        ]
    )
    rf_best, rf_params = _tune_model(
        "Random Forest (Tuned)",
        rf_base,
        {
            "clf__max_depth": [8, 12],
            "clf__min_samples_leaf": [3, 6],
            "clf__max_features": ["sqrt", 0.3],
        },
        X_train,
        y_train,
        cv,
    )

    # 5. HistGradientBoosting (Tuned)
    hgb_base = Pipeline(
        [
            ("pre", build_preprocessor(use_engineered_features=True, scale_numeric=False)),
            ("clf", HistGradientBoostingClassifier(random_state=RANDOM_STATE, max_iter=220)),
        ]
    )
    hgb_best, hgb_params = _tune_model(
        "HistGradientBoosting (Tuned)",
        hgb_base,
        {
            "clf__learning_rate": [0.025, 0.04],
            "clf__max_leaf_nodes": [15, 31],
            "clf__min_samples_leaf": [25],
            "clf__l2_regularization": [0.5, 3.0],
        },
        X_train,
        y_train,
        cv,
    )

    # 6. LightGBM (Tuned) — n_jobs=1 evita contención OpenMP dentro de joblib loky
    lgb_base = Pipeline(
        [
            ("pre", build_preprocessor(use_engineered_features=True, scale_numeric=False)),
            (
                "clf",
                LGBMClassifier(
                    n_estimators=260,
                    subsample=0.8,
                    subsample_freq=1,
                    random_state=RANDOM_STATE,
                    n_jobs=1,
                    verbose=-1,
                ),
            ),
        ]
    )
    lgb_best, lgb_params = _tune_model(
        "LightGBM (Tuned)",
        lgb_base,
        {
            "clf__learning_rate": [0.02, 0.035],
            "clf__num_leaves": [7, 15],
            "clf__min_child_samples": [30, 50],
            "clf__colsample_bytree": [0.75],
            "clf__reg_lambda": [2.0],
        },
        X_train,
        y_train,
        cv,
    )

    # 7. XGBoost (Tuned) — n_jobs=1 evita contención OpenMP dentro de joblib loky
    xgb_base = Pipeline(
        [
            ("pre", build_preprocessor(use_engineered_features=True, scale_numeric=False)),
            (
                "clf",
                XGBClassifier(
                    n_estimators=260,
                    subsample=0.8,
                    eval_metric="logloss",
                    tree_method="hist",
                    random_state=RANDOM_STATE,
                    n_jobs=1,
                ),
            ),
        ]
    )
    xgb_best, xgb_params = _tune_model(
        "XGBoost (Tuned)",
        xgb_base,
        {
            "clf__learning_rate": [0.02, 0.035],
            "clf__max_depth": [2, 3],
            "clf__min_child_weight": [5, 10],
            "clf__colsample_bytree": [0.75],
            "clf__reg_lambda": [2.0],
        },
        X_train,
        y_train,
        cv,
    )

    base_candidates = {
        "Dummy (Baseline)": (dummy_pipe, {}),
        "Regresión Logística (Raw)": (lr_raw_best, lr_raw_params),
        "Regresión Logística (Feature Eng.)": (lr_fe_best, lr_fe_params),
        "Random Forest (Tuned)": (rf_best, rf_params),
        "HistGradientBoosting (Tuned)": (hgb_best, hgb_params),
        "LightGBM (Tuned)": (lgb_best, lgb_params),
        "XGBoost (Tuned)": (xgb_best, xgb_params),
    }

    cv_rows: List[Dict[str, Any]] = []
    for name, (est, params) in base_candidates.items():
        metrics = _evaluate_cv(est, X_train, y_train, cv)
        cv_rows.append({"model": name, "params": params, **metrics})
        print(
            f"   CV {name:36s} | AP={metrics['ap_mean']:.4f}±{metrics['ap_std']:.4f} | "
            f"ROC-AUC={metrics['roc_auc_mean']:.4f} | Brier={metrics['brier_mean']:.4f}"
        )

    # 8. Soft Voting Ensemble de 3 modelos diversos (LogReg-FE + mejor GBDT + 2º mejor árbol/GBDT)
    gbdt_pool = [r for r in cv_rows if r["model"] in ("HistGradientBoosting (Tuned)", "LightGBM (Tuned)", "XGBoost (Tuned)", "Random Forest (Tuned)")]
    gbdt_pool.sort(key=lambda r: r["ap_mean"], reverse=True)
    second_name = gbdt_pool[0]["model"]
    third_name = gbdt_pool[1]["model"]

    ens_uncal = VotingClassifier(
        estimators=[
            ("lr_fe", base_candidates["Regresión Logística (Feature Eng.)"][0]),
            ("m2", base_candidates[second_name][0]),
            ("m3", base_candidates[third_name][0]),
        ],
        voting="soft",
        weights=[2, 2, 1],
    )
    ens_metrics = _evaluate_cv(ens_uncal, X_train, y_train, cv)
    ens_label = "Ensemble Calibrado (Soft Voting)"
    ens_selected = ens_uncal
    ens_calibrated_flag = False

    # Evaluamos calibración sigmoide (Platt scaling) usando cv=5
    ens_sig = CalibratedClassifierCV(estimator=ens_uncal, method="sigmoid", cv=CV_SPLITS)
    ens_sig_metrics = _evaluate_cv(ens_sig, X_train, y_train, cv)

    if (
        ens_sig_metrics["brier_mean"] < ens_metrics["brier_mean"]
        and ens_sig_metrics["ap_mean"] >= ens_metrics["ap_mean"] - 0.002
    ):
        ens_selected = ens_sig
        ens_metrics = ens_sig_metrics
        ens_calibrated_flag = True

    ens_params = {
        "members": ["Regresión Logística (Feature Eng.)", second_name, third_name],
        "weights": [2, 2, 1],
        "sigmoid_calibrated": ens_calibrated_flag,
    }
    cv_rows.append({"model": ens_label, "params": ens_params, **ens_metrics})
    base_candidates[ens_label] = (ens_selected, ens_params)
    print(
        f"   CV {ens_label:36s} | AP={ens_metrics['ap_mean']:.4f}±{ens_metrics['ap_std']:.4f} | "
        f"ROC-AUC={ens_metrics['roc_auc_mean']:.4f} | Brier={ens_metrics['brier_mean']:.4f} "
        f"(calibrated={ens_calibrated_flag})"
    )

    cv_df = pd.DataFrame(cv_rows).sort_values("ap_mean", ascending=False).reset_index(drop=True)
    champion_name = str(cv_df.loc[0, "model"])
    champion_est = base_candidates[champion_name][0]
    champion_cv_ap = float(cv_df.loc[0, "ap_mean"])
    champion_cv_brier = float(cv_df.loc[0, "brier_mean"])

    # Comprobar si calibración sigmoide mejora al campeón si no es ya el ensemble calibrado
    is_calibrated = ens_calibrated_flag if champion_name == ens_label else False
    if champion_name != ens_label and champion_name != "Dummy (Baseline)":
        champ_cal = CalibratedClassifierCV(estimator=champion_est, method="sigmoid", cv=CV_SPLITS)
        champ_cal_metrics = _evaluate_cv(champ_cal, X_train, y_train, cv)
        if (
            champ_cal_metrics["brier_mean"] < champion_cv_brier
            and champ_cal_metrics["ap_mean"] >= champion_cv_ap - 0.002
        ):
            champion_est = champ_cal
            is_calibrated = True
            print(
                f"   Calibración sigmoide aplicada a '{champion_name}': "
                f"Brier {champion_cv_brier:.4f} -> {champ_cal_metrics['brier_mean']:.4f}"
            )

    print(f"\n3. Modelo campeón seleccionado en CV: {champion_name} (AP={champion_cv_ap:.4f})")

    # OOF predictions para selección estricta de umbrales sin tocar X_test
    print("4. Optimizando umbrales con predicciones Out-of-Fold (X_train)...")
    oof_proba = cross_val_predict(
        champion_est, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1
    )[:, 1]
    opt_thresholds = select_optimal_thresholds(
        y_oof=y_train.to_numpy(),
        proba_oof=oof_proba,
        monthly_charges_oof=X_train["MonthlyCharges"].to_numpy(),
        offer_cost=DEFAULT_OFFER_COST,
        save_rate=DEFAULT_SAVE_RATE,
        retention_months=DEFAULT_RETENTION_MONTHS,
    )
    f1_threshold = opt_thresholds["f1_threshold"]
    business_threshold = opt_thresholds["business_threshold"]
    print(f"   Umbral óptimo F1 (OOF): {f1_threshold:.3f}")
    print(f"   Umbral óptimo ROI (OOF): {business_threshold:.3f}")

    # Entrenamiento final sobre todo X_train y evaluación ÚNICA sobre X_test
    print("5. Entrenando campeón en todo X_train y evaluando una sola vez en X_test...")
    champion_est.fit(X_train, y_train)
    y_test_arr = y_test.to_numpy()
    y_test_proba = champion_est.predict_proba(X_test)[:, 1]
    test_charges = X_test["MonthlyCharges"].to_numpy()

    test_at_050 = _metrics_at_threshold(y_test_arr, y_test_proba, 0.50)
    test_at_f1 = _metrics_at_threshold(y_test_arr, y_test_proba, f1_threshold)
    test_at_biz = _metrics_at_threshold(y_test_arr, y_test_proba, business_threshold)
    biz_at_default = evaluate_threshold_business(
        y_test_arr,
        y_test_proba,
        test_charges,
        threshold=business_threshold,
        offer_cost=DEFAULT_OFFER_COST,
        save_rate=DEFAULT_SAVE_RATE,
        retention_months=DEFAULT_RETENTION_MONTHS,
    )

    print(
        f"   TEST | ROC-AUC={test_at_050['roc_auc']:.4f} | AP={test_at_050['average_precision']:.4f} | "
        f"Brier={test_at_050['brier_score']:.4f} | ECE={test_at_050['ece']:.4f}"
    )

    # Curvas PR, ROC y Calibración
    prec_curve, rec_curve, _ = precision_recall_curve(y_test_arr, y_test_proba)
    fpr, tpr, _ = roc_curve(y_test_arr, y_test_proba)
    prob_true, prob_pred = calibration_curve(y_test_arr, y_test_proba, n_bins=10, strategy="uniform")

    curves = {
        "pr_curve": _downsample_xy(rec_curve, prec_curve, max_points=130),
        "roc_curve": _downsample_xy(fpr, tpr, max_points=130),
        "calibration_curve": [
            {"predicted": round(float(p), 4), "observed": round(float(t), 4)}
            for p, t in zip(prob_pred, prob_true)
        ],
    }

    # Decile Lift en test
    decile_lift = compute_decile_lift(y_test_arr, y_test_proba, test_charges, n_deciles=10)
    print(
        f"   Lift D1={decile_lift[0]['decile_lift']}× | "
        f"Captura acumulada Top 20%={decile_lift[1]['cum_churn_captured_pct']}%"
    )

    # Permutation Importance global sobre las 19 variables originales
    print("6. Calculando Permutation Importance (19 variables originales, 15 repeticiones)...")
    perm_df = compute_global_permutation_importance(
        champion_est, X_test, y_test, n_repeats=15, random_state=RANDOM_STATE
    )

    # Validación de las 5 hipótesis del EDA con ablación CV real de 'gender'
    print("7. Validando las 5 hipótesis del EDA (H1–H5)...")
    hypotheses_report = run_hypotheses_analysis(raw_df)

    # Muestra estratificada background (30 filas de X_train) para Shapley local
    bg_df, _, _, _ = train_test_split(
        X_train, y_train, train_size=30, stratify=y_train, random_state=RANDOM_STATE
    )
    bg_records = bg_df[ALL_RAW_FEATURES].to_dict(orient="records")

    # Portfolio scored (1,409 clientes holdout test)
    high_thr = 0.50
    med_thr = 0.25
    portfolio_rows = []
    for i in range(len(X_test)):
        row = X_test.iloc[i].to_dict()
        prob = float(y_test_proba[i])
        monthly = float(row["MonthlyCharges"])
        portfolio_rows.append(
            {
                "customerID": str(ids_test.iloc[i]),
                **{k: (float(v) if k in ("tenure", "MonthlyCharges", "TotalCharges") else str(v)) for k, v in row.items()},
                "churn_probability": round(prob, 4),
                "churn_probability_pct": round(prob * 100.0, 2),
                "risk_tier": assign_risk_tier(prob, high_threshold=high_thr, medium_threshold=med_thr),
                "actual_churn": int(y_test_arr[i]),
                "monthly_revenue_at_risk": round(monthly * prob, 2),
                "annual_revenue_at_risk": round(monthly * 12.0 * prob, 2),
            }
        )

    portfolio_rows.sort(key=lambda r: r["churn_probability"], reverse=True)

    # Estadísticas globales de resumen
    tier_counts = {"Alto": 0, "Medio": 0, "Bajo": 0}
    for r in portfolio_rows:
        tier_counts[r["risk_tier"]] += 1

    metadata = {
        "model_version": "1.0.0",
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "champion_model": champion_name,
        "is_calibrated": is_calibrated,
        "dataset": {
            "total_records": int(len(raw_df)),
            "train_records": int(len(X_train)),
            "test_records": int(len(X_test)),
            "baseline_churn_rate_pct": round(float(y_train.mean() * 100.0), 2),
            "test_churn_rate_pct": round(float(y_test.mean() * 100.0), 2),
            "test_monthly_revenue_total": round(float(test_charges.sum()), 2),
            "test_monthly_revenue_at_risk": round(
                float((test_charges * y_test_proba).sum()), 2
            ),
            "risk_tier_counts": tier_counts,
        },
        "thresholds": {
            "default": 0.50,
            "f1_optimal_oof": f1_threshold,
            "business_optimal_oof": business_threshold,
            "high_risk_tier": high_thr,
            "medium_risk_tier": med_thr,
        },
        "business_defaults": {
            "offer_cost": DEFAULT_OFFER_COST,
            "save_rate": DEFAULT_SAVE_RATE,
            "retention_months": DEFAULT_RETENTION_MONTHS,
        },
        "cv_results": cv_df.drop(columns=["params"]).to_dict(orient="records"),
        "champion_params": base_candidates[champion_name][1],
        "test_metrics": {
            "at_050": test_at_050,
            "at_f1_optimal": test_at_f1,
            "at_business_optimal": test_at_biz,
            "business_at_optimal_oof": biz_at_default,
        },
        "curves": curves,
        "decile_lift": decile_lift,
        "permutation_importance": perm_df.round(5).to_dict(orient="records"),
        "segments": _segment_breakdown(raw_df),
    }

    # Guardado de artefactos
    print("8. Guardando modelos y reportes...")
    joblib.dump(champion_est, MODEL_PATH, compress=3)
    METADATA_PATH.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    SHAP_BACKGROUND_PATH.write_text(
        json.dumps(bg_records, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    PORTFOLIO_SCORED_PATH.write_text(
        json.dumps(portfolio_rows, ensure_ascii=False), encoding="utf-8"
    )

    cv_df.drop(columns=["params"]).to_csv(REPORTS_DIR / "model_cv_results.csv", index=False)
    pd.DataFrame(
        [
            {"setting": "default_0.50", **test_at_050},
            {"setting": f"f1_oof_{f1_threshold:.3f}", **test_at_f1},
            {"setting": f"biz_oof_{business_threshold:.3f}", **test_at_biz},
        ]
    ).to_csv(REPORTS_DIR / "model_test_metrics.csv", index=False)
    perm_df.to_csv(REPORTS_DIR / "permutation_importance.csv", index=False)
    pd.DataFrame(decile_lift).to_csv(REPORTS_DIR / "decile_lift.csv", index=False)
    HYPOTHESES_PATH.write_text(
        json.dumps(hypotheses_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    model_mb = MODEL_PATH.stat().st_size / (1024 * 1024)
    print(f"   Modelo guardado: {MODEL_PATH} ({model_mb:.2f} MB)")
    print(f"   Completado en {time.time() - t0:.1f} s.")


if __name__ == "__main__":
    main()
