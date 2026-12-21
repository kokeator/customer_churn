"""Carga, descarga automática y limpieza del dataset IBM Telco Customer Churn."""

from pathlib import Path
from typing import Tuple
import urllib.request

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    ALL_RAW_FEATURES,
    DATASET_URL,
    ID_COLUMN,
    RANDOM_STATE,
    RAW_CATEGORICAL_FEATURES,
    RAW_DATA_PATH,
    RAW_NUMERIC_FEATURES,
    TARGET_COLUMN,
    TEST_SIZE,
)


def ensure_dataset(path: Path = RAW_DATA_PATH, url: str = DATASET_URL) -> Path:
    """Descarga el CSV oficial de IBM si no existe localmente (nunca sobrescribe)."""
    target = Path(path)
    if target.exists() and target.stat().st_size > 0:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "customer-churn-project/1.0"})
    with urllib.request.urlopen(req, timeout=30) as response:
        content = response.read()
    target.write_bytes(content)
    return target


def load_raw_dataset(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Carga el CSV original sin modificarlo en disco."""
    csv_path = ensure_dataset(path)
    return pd.read_csv(csv_path)


def normalize_senior_citizen(series: pd.Series) -> pd.Series:
    """Normaliza SeniorCitizen a cadena '0' o '1' aceptando int, float, bool o texto."""
    mapping = {
        "1": "1",
        "1.0": "1",
        "yes": "1",
        "si": "1",
        "sí": "1",
        "true": "1",
        "0": "0",
        "0.0": "0",
        "no": "0",
        "false": "0",
    }
    normalized = series.astype(str).str.strip().str.lower().map(mapping)
    return normalized.fillna("0").astype(str)


def clean_features_df(df: pd.DataFrame, require_all_columns: bool = True) -> pd.DataFrame:
    """Limpia y tipa de forma determinista las 19 columnas de entrada (compatible pandas 3.x)."""
    missing_cols = [col for col in ALL_RAW_FEATURES if col not in df.columns]
    if missing_cols and require_all_columns:
        raise ValueError(f"Faltan columnas requeridas en el dataset: {missing_cols}")

    out = pd.DataFrame(index=df.index)
    for col in ALL_RAW_FEATURES:
        if col not in df.columns:
            out[col] = 0.0 if col in RAW_NUMERIC_FEATURES else "No"
        else:
            out[col] = df[col].copy()

    # Variables numéricas explícitas (los 11 blancos de TotalCharges corresponden a tenure=0)
    out["tenure"] = pd.to_numeric(out["tenure"], errors="coerce").fillna(0.0).clip(lower=0.0)
    out["MonthlyCharges"] = (
        pd.to_numeric(out["MonthlyCharges"], errors="coerce").fillna(0.0).clip(lower=0.0)
    )
    out["TotalCharges"] = (
        pd.to_numeric(out["TotalCharges"], errors="coerce").fillna(0.0).clip(lower=0.0)
    )

    # Variables categóricas explícitas (evita select_dtypes(include="object") en pandas 3.x)
    for col in RAW_CATEGORICAL_FEATURES:
        if col == "SeniorCitizen":
            out[col] = normalize_senior_citizen(out[col])
        else:
            cleaned = out[col].where(out[col].notna(), "No").astype(str).str.strip()
            cleaned = cleaned.replace("", "No")
            out[col] = cleaned

    # Cast numéricos a float64 estándar para consistencia con sklearn/shap/numpy
    for col in RAW_NUMERIC_FEATURES:
        out[col] = out[col].astype(np.float64)

    return out


def prepare_train_test(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series, pd.Series]:
    """Reproduce exactamente la partición estratificada 80/20 del notebook 02."""
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"No se encuentra la variable objetivo '{TARGET_COLUMN}'.")

    ids = (
        df[ID_COLUMN].astype(str).reset_index(drop=True)
        if ID_COLUMN in df.columns
        else pd.Series([f"CUST-{i:04d}" for i in range(len(df))], name=ID_COLUMN)
    )
    y = df[TARGET_COLUMN].astype(str).str.strip().map({"No": 0, "Yes": 1})
    if y.isna().any():
        bad = df.loc[y.isna(), TARGET_COLUMN].unique().tolist()
        raise ValueError(f"Valores no reconocidos en '{TARGET_COLUMN}': {bad}")
    y = y.astype(int).reset_index(drop=True)

    X = clean_features_df(df).reset_index(drop=True)

    X_train, X_test, y_train, y_test, ids_train, ids_test = train_test_split(
        X, y, ids, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    return (
        X_train.reset_index(drop=True),
        X_test.reset_index(drop=True),
        y_train.reset_index(drop=True),
        y_test.reset_index(drop=True),
        ids_train.reset_index(drop=True),
        ids_test.reset_index(drop=True),
    )
