"""Esquemas Pydantic v2 estrictos para validación de entrada en la API REST."""

from typing import Literal, Optional, Union

from pydantic import BaseModel, Field, field_validator


class CustomerInput(BaseModel):
    customerID: Optional[str] = Field(default=None, description="Identificador opcional del cliente")
    gender: Literal["Female", "Male"] = Field(default="Female")
    SeniorCitizen: Union[int, str] = Field(default="0")
    Partner: Literal["No", "Yes"] = Field(default="No")
    Dependents: Literal["No", "Yes"] = Field(default="No")
    tenure: float = Field(default=6, ge=0, le=120, description="Meses de antigüedad")
    PhoneService: Literal["No", "Yes"] = Field(default="Yes")
    MultipleLines: Literal["No", "No phone service", "Yes"] = Field(default="No")
    InternetService: Literal["DSL", "Fiber optic", "No"] = Field(default="Fiber optic")
    OnlineSecurity: Literal["No", "No internet service", "Yes"] = Field(default="No")
    OnlineBackup: Literal["No", "No internet service", "Yes"] = Field(default="No")
    DeviceProtection: Literal["No", "No internet service", "Yes"] = Field(default="No")
    TechSupport: Literal["No", "No internet service", "Yes"] = Field(default="No")
    StreamingTV: Literal["No", "No internet service", "Yes"] = Field(default="No")
    StreamingMovies: Literal["No", "No internet service", "Yes"] = Field(default="No")
    Contract: Literal["Month-to-month", "One year", "Two year"] = Field(default="Month-to-month")
    PaperlessBilling: Literal["No", "Yes"] = Field(default="Yes")
    PaymentMethod: Literal[
        "Bank transfer (automatic)",
        "Credit card (automatic)",
        "Electronic check",
        "Mailed check",
    ] = Field(default="Electronic check")
    MonthlyCharges: float = Field(default=85.0, ge=0, le=500, description="Cargo mensual en USD")
    TotalCharges: float = Field(default=510.0, ge=0, le=50000, description="Cargo acumulado en USD")

    @field_validator("SeniorCitizen", mode="before")
    @classmethod
    def validate_senior(cls, v):
        s = str(v).strip().lower()
        if s in ("1", "1.0", "yes", "si", "sí", "true"):
            return "1"
        if s in ("0", "0.0", "no", "false"):
            return "0"
        raise ValueError("SeniorCitizen debe ser 0/1, '0'/'1' o 'Yes'/'No'.")


class PredictRequest(CustomerInput):
    include_explain: bool = Field(default=True)
    include_what_if: bool = Field(default=True)


class ROISimulationRequest(BaseModel):
    threshold: float = Field(default=0.35, ge=0.05, le=0.95)
    offer_cost: float = Field(default=40.0, ge=0.0, le=1000.0)
    save_rate: float = Field(default=0.30, ge=0.01, le=1.0)
    retention_months: int = Field(default=12, ge=1, le=36)
