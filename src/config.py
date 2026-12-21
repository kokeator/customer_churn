"""Configuración central, rutas, esquema y etiquetas en español del proyecto."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "Telco-Customer-Churn.csv"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
APP_DIR = ROOT_DIR / "app"

MODEL_PATH = MODELS_DIR / "churn_model.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"
SHAP_BACKGROUND_PATH = MODELS_DIR / "shap_background.json"
PORTFOLIO_SCORED_PATH = MODELS_DIR / "portfolio_scored.json"
HYPOTHESES_PATH = REPORTS_DIR / "hypotheses_analysis.json"

DATASET_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_SPLITS = 5

ID_COLUMN = "customerID"
TARGET_COLUMN = "Churn"

RAW_NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]

RAW_CATEGORICAL_FEATURES = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

ALL_RAW_FEATURES = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
]

ADDON_SERVICE_COLUMNS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

PROTECTION_SERVICE_COLUMNS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
]

STREAMING_SERVICE_COLUMNS = ["StreamingTV", "StreamingMovies"]

ENGINEERED_NUMERIC_FEATURES = [
    "num_addon_services",
    "num_protection_services",
    "num_streaming_services",
    "has_protection_bundle",
    "is_automatic_payment",
    "is_electronic_check",
    "avg_monthly_spend",
    "charge_delta",
    "charge_per_service",
    "is_new_customer",
    "fiber_no_support",
    "monthly_fiber_echeck",
    "contract_tenure_ratio",
]

ENGINEERED_CATEGORICAL_FEATURES = ["tenure_group"]

ALLOWED_CATEGORIES = {
    "gender": ["Female", "Male"],
    "SeniorCitizen": ["0", "1"],
    "Partner": ["No", "Yes"],
    "Dependents": ["No", "Yes"],
    "PhoneService": ["No", "Yes"],
    "MultipleLines": ["No", "No phone service", "Yes"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["No", "No internet service", "Yes"],
    "OnlineBackup": ["No", "No internet service", "Yes"],
    "DeviceProtection": ["No", "No internet service", "Yes"],
    "TechSupport": ["No", "No internet service", "Yes"],
    "StreamingTV": ["No", "No internet service", "Yes"],
    "StreamingMovies": ["No", "No internet service", "Yes"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["No", "Yes"],
    "PaymentMethod": [
        "Bank transfer (automatic)",
        "Credit card (automatic)",
        "Electronic check",
        "Mailed check",
    ],
}

FEATURE_LABELS_ES = {
    "gender": "Género",
    "SeniorCitizen": "Mayor de 65 años",
    "Partner": "Con pareja",
    "Dependents": "Con dependientes",
    "tenure": "Antigüedad (meses)",
    "PhoneService": "Servicio telefónico",
    "MultipleLines": "Líneas múltiples",
    "InternetService": "Servicio de internet",
    "OnlineSecurity": "Seguridad online",
    "OnlineBackup": "Copia de seguridad",
    "DeviceProtection": "Protección de dispositivo",
    "TechSupport": "Soporte técnico",
    "StreamingTV": "TV en streaming",
    "StreamingMovies": "Películas en streaming",
    "Contract": "Tipo de contrato",
    "PaperlessBilling": "Factura electrónica",
    "PaymentMethod": "Método de pago",
    "MonthlyCharges": "Cargo mensual ($)",
    "TotalCharges": "Cargo total ($)",
}

VALUE_LABELS_ES = {
    "Female": "Mujer",
    "Male": "Hombre",
    "0": "No",
    "1": "Sí",
    "Yes": "Sí",
    "No": "No",
    "No phone service": "Sin teléfono",
    "No internet service": "Sin internet",
    "DSL": "DSL",
    "Fiber optic": "Fibra óptica",
    "Month-to-month": "Mensual",
    "One year": "Anual (1 año)",
    "Two year": "Bienal (2 años)",
    "Bank transfer (automatic)": "Transferencia automática",
    "Credit card (automatic)": "Tarjeta automática",
    "Electronic check": "Cheque electrónico",
    "Mailed check": "Cheque postal",
}

DEFAULT_OFFER_COST = 40.0
DEFAULT_SAVE_RATE = 0.30
DEFAULT_RETENTION_MONTHS = 12


def format_value_es(feature: str, value) -> str:
    """Devuelve una representación legible en español para el valor de una variable."""
    if feature == "tenure":
        months = int(round(float(value)))
        return "1 mes" if months == 1 else f"{months} meses"
    if feature in ("MonthlyCharges", "TotalCharges"):
        return f"${float(value):,.2f}"
    key = str(value).strip()
    return VALUE_LABELS_ES.get(key, key)
