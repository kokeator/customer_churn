"""Pruebas unitarias de limpieza de datos e ingeniería de variables."""

import numpy as np
import pandas as pd
import pytest

from src.config import ALL_RAW_FEATURES
from src.data import clean_features_df, load_raw_dataset, prepare_train_test
from src.features import TelcoFeatureEngineer, build_preprocessor


def _sample_customer(**overrides):
    base = {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 10,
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
        "MonthlyCharges": 90.0,
        "TotalCharges": 900.0,
    }
    base.update(overrides)
    return base


def test_raw_dataset_integrity():
    df = load_raw_dataset()
    assert df.shape == (7043, 21)
    assert df["TotalCharges"].astype(str).str.strip().eq("").sum() == 11
    assert (df["Churn"] == "Yes").sum() == 1869


def test_clean_features_handles_blanks_and_senior_variants():
    df = pd.DataFrame(
        [
            _sample_customer(TotalCharges="   ", tenure=0, SeniorCitizen=1),
            _sample_customer(TotalCharges="125.5", SeniorCitizen="Yes"),
            _sample_customer(TotalCharges=None, SeniorCitizen="0"),
            _sample_customer(TotalCharges="250.0", SeniorCitizen="No"),
        ]
    )
    cleaned = clean_features_df(df)
    assert list(cleaned.columns) == ALL_RAW_FEATURES
    assert cleaned["TotalCharges"].iloc[0] == 0.0
    assert cleaned["TotalCharges"].iloc[2] == 0.0
    assert cleaned["SeniorCitizen"].tolist() == ["1", "1", "0", "0"]
    assert cleaned.isna().sum().sum() == 0


def test_clean_features_raises_on_missing_required_column():
    df = pd.DataFrame([{"tenure": 5, "MonthlyCharges": 50.0}])
    with pytest.raises(ValueError, match="Faltan columnas requeridas"):
        clean_features_df(df, require_all_columns=True)


def test_prepare_train_test_stratification():
    raw = load_raw_dataset()
    X_train, X_test, y_train, y_test, ids_train, ids_test = prepare_train_test(raw)
    assert len(X_train) == 5634
    assert len(X_test) == 1409
    assert len(ids_train) == len(X_train)
    assert len(ids_test) == len(X_test)
    assert abs(y_train.mean() - y_test.mean()) < 0.002


def test_feature_engineer_tenure_zero_and_unknown_category():
    df = pd.DataFrame(
        [
            _sample_customer(tenure=0, TotalCharges=" ", MonthlyCharges=75.0),
            _sample_customer(Contract="UnknownPlan", PaymentMethod="Crypto"),
        ]
    )
    eng = TelcoFeatureEngineer(enabled=True)
    out = eng.fit_transform(df)
    assert out["avg_monthly_spend"].iloc[0] == 75.0
    assert np.isfinite(out["avg_monthly_spend"].to_numpy()).all()
    assert np.isfinite(out["charge_per_service"].to_numpy()).all()
    assert out["tenure_group"].iloc[0] == "0-6m"
    assert out["is_new_customer"].iloc[0] == 1.0
    assert out["fiber_no_support"].iloc[0] == 1.0
    assert out["monthly_fiber_echeck"].iloc[0] == 1.0

    # El preprocessor debe aceptar categorías desconocidas sin error
    pre = build_preprocessor(use_engineered_features=True, scale_numeric=True)
    X_fit = pd.DataFrame([_sample_customer(), _sample_customer(Contract="Two year", InternetService="No")])
    pre.fit(X_fit)
    X_tr = pre.transform(df)
    assert np.isfinite(X_tr).all()
