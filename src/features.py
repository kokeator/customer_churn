"""Ingeniería de variables y preprocesamiento sin fuga de información (leakage-free)."""

from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    ADDON_SERVICE_COLUMNS,
    ALL_RAW_FEATURES,
    ENGINEERED_CATEGORICAL_FEATURES,
    ENGINEERED_NUMERIC_FEATURES,
    PROTECTION_SERVICE_COLUMNS,
    RAW_CATEGORICAL_FEATURES,
    RAW_NUMERIC_FEATURES,
    STREAMING_SERVICE_COLUMNS,
)
from src.data import clean_features_df

_CONTRACT_MONTHS = {
    "Month-to-month": 1.0,
    "One year": 12.0,
    "Two year": 24.0,
}


class TelcoFeatureEngineer(BaseEstimator, TransformerMixin):
    """Transformador determinista por fila que añade variables de dominio Telco.

    No aprende parámetros globales de los datos, por lo que es seguro dentro de
    cualquier Pipeline de validación cruzada y durante inferencia individual o batch.
    """

    def __init__(self, enabled: bool = True):
        self.enabled = enabled

    def fit(self, X, y=None):
        return self

    def transform(self, X) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            raw_df = X.copy()
        else:
            raw_df = pd.DataFrame(X, columns=ALL_RAW_FEATURES)

        out = clean_features_df(raw_df, require_all_columns=False)

        if not self.enabled:
            return out

        tenure = out["tenure"].to_numpy(dtype=np.float64)
        monthly = out["MonthlyCharges"].to_numpy(dtype=np.float64)
        total = out["TotalCharges"].to_numpy(dtype=np.float64)

        addon_count = np.zeros(len(out), dtype=np.float64)
        for col in ADDON_SERVICE_COLUMNS:
            addon_count += (out[col].to_numpy() == "Yes").astype(np.float64)

        protection_count = np.zeros(len(out), dtype=np.float64)
        for col in PROTECTION_SERVICE_COLUMNS:
            protection_count += (out[col].to_numpy() == "Yes").astype(np.float64)

        streaming_count = np.zeros(len(out), dtype=np.float64)
        for col in STREAMING_SERVICE_COLUMNS:
            streaming_count += (out[col].to_numpy() == "Yes").astype(np.float64)

        has_protection_bundle = (
            (out["OnlineSecurity"].to_numpy() == "Yes")
            | (out["TechSupport"].to_numpy() == "Yes")
        ).astype(np.float64)

        payment = out["PaymentMethod"].astype(str).str.lower()
        is_automatic_payment = payment.str.contains("automatic", regex=False).to_numpy(
            dtype=np.float64
        )
        is_electronic_check = (out["PaymentMethod"].to_numpy() == "Electronic check").astype(
            np.float64
        )

        # Evita división por cero para clientes con tenure == 0
        avg_monthly_spend = np.where(tenure > 0.0, total / np.where(tenure > 0.0, tenure, 1.0), monthly)
        charge_delta = monthly - avg_monthly_spend

        total_services = (
            addon_count
            + (out["PhoneService"].to_numpy() == "Yes").astype(np.float64)
            + (out["InternetService"].to_numpy() != "No").astype(np.float64)
        )
        charge_per_service = monthly / (1.0 + total_services)

        is_new_customer = (tenure <= 6.0).astype(np.float64)
        fiber_no_support = (
            (out["InternetService"].to_numpy() == "Fiber optic")
            & (out["TechSupport"].to_numpy() == "No")
            & (out["OnlineSecurity"].to_numpy() == "No")
        ).astype(np.float64)

        monthly_fiber_echeck = (
            (out["Contract"].to_numpy() == "Month-to-month")
            & (out["InternetService"].to_numpy() == "Fiber optic")
            & (out["PaymentMethod"].to_numpy() == "Electronic check")
        ).astype(np.float64)

        contract_months = (
            out["Contract"].map(_CONTRACT_MONTHS).fillna(1.0).to_numpy(dtype=np.float64)
        )
        contract_tenure_ratio = tenure / contract_months

        tenure_group = np.select(
            [
                tenure <= 6.0,
                tenure <= 12.0,
                tenure <= 24.0,
                tenure <= 48.0,
            ],
            ["0-6m", "7-12m", "13-24m", "25-48m"],
            default="49-72m",
        )

        out["num_addon_services"] = addon_count
        out["num_protection_services"] = protection_count
        out["num_streaming_services"] = streaming_count
        out["has_protection_bundle"] = has_protection_bundle
        out["is_automatic_payment"] = is_automatic_payment
        out["is_electronic_check"] = is_electronic_check
        out["avg_monthly_spend"] = avg_monthly_spend
        out["charge_delta"] = charge_delta
        out["charge_per_service"] = charge_per_service
        out["is_new_customer"] = is_new_customer
        out["fiber_no_support"] = fiber_no_support
        out["monthly_fiber_echeck"] = monthly_fiber_echeck
        out["contract_tenure_ratio"] = contract_tenure_ratio
        out["tenure_group"] = tenure_group

        return out


def build_preprocessor(
    use_engineered_features: bool = True,
    scale_numeric: bool = True,
    drop_columns: Optional[List[str]] = None,
) -> Pipeline:
    """Construye el Pipeline completo de ingeniería de variables + ColumnTransformer."""
    dropped = set(drop_columns or [])

    num_cols = [c for c in RAW_NUMERIC_FEATURES if c not in dropped]
    cat_cols = [c for c in RAW_CATEGORICAL_FEATURES if c not in dropped]

    if use_engineered_features:
        num_cols = num_cols + [c for c in ENGINEERED_NUMERIC_FEATURES if c not in dropped]
        cat_cols = cat_cols + [c for c in ENGINEERED_CATEGORICAL_FEATURES if c not in dropped]

    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_steps = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]

    transformer = ColumnTransformer(
        transformers=[
            ("num", Pipeline(steps=num_steps), num_cols),
            ("cat", Pipeline(steps=cat_steps), cat_cols),
        ],
        remainder="drop",
    )

    return Pipeline(
        steps=[
            ("engineer", TelcoFeatureEngineer(enabled=use_engineered_features)),
            ("column_transformer", transformer),
        ]
    )
