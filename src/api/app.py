"""Aplicación FastAPI que sirve la API REST y la interfaz visual editorial."""

import io
from contextlib import asynccontextmanager
from typing import Optional

import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from src.api.schemas import CustomerInput, PredictRequest, ROISimulationRequest
from src.config import APP_DIR
from src.inference import ChurnPredictor

_predictor: Optional[ChurnPredictor] = None


def get_predictor() -> ChurnPredictor:
    global _predictor
    if _predictor is None:
        _predictor = ChurnPredictor()
    return _predictor


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Pre-carga el modelo y artefactos en arranque
    get_predictor()
    yield


app = FastAPI(
    title="Telecom Customer Churn API",
    description=(
        "API de predicción calibrada de abandono de clientes, explicabilidad Shapley local, "
        "simulación contrafactual What-If y optimización de umbral por ROI."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/api/health")
def health():
    return get_predictor().get_health()


@app.get("/api/overview")
def overview():
    return get_predictor().get_overview()


@app.get("/api/model/metrics")
def model_metrics():
    return get_predictor().get_model_metrics()


@app.get("/api/hypotheses")
def hypotheses():
    return get_predictor().get_hypotheses()


@app.get("/api/portfolio")
def portfolio(
    risk_tier: Optional[str] = Query(default=None),
    contract: Optional[str] = Query(default=None),
    internet: Optional[str] = Query(default=None),
    search: Optional[str] = Query(default=None),
    limit: int = Query(default=150, ge=1, le=2000),
):
    return get_predictor().get_portfolio(
        risk_tier=risk_tier,
        contract=contract,
        internet=internet,
        search=search,
        limit=limit,
    )


@app.get("/api/portfolio/sample-csv")
def portfolio_sample_csv(rows: int = Query(default=500, ge=10, le=1409)):
    csv_text = get_predictor().get_sample_csv(n_rows=rows)
    return PlainTextResponse(
        content=csv_text,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="telco_sample_clientes.csv"'},
    )


@app.post("/api/predict")
def predict_single(payload: PredictRequest):
    data = payload.model_dump(exclude={"include_explain", "include_what_if"})
    return get_predictor().predict_one(
        data,
        include_explain=payload.include_explain,
        include_what_if=payload.include_what_if,
    )


@app.post("/api/predict/batch")
async def predict_batch(request: Request):
    """Acepta tanto subida multipart/form-data (CSV) como cuerpo JSON con lista de clientes."""
    content_type = request.headers.get("content-type", "").lower()

    if "multipart/form-data" in content_type:
        form = await request.form()
        upload = form.get("file")
        if upload is None or not hasattr(upload, "read"):
            raise HTTPException(
                status_code=422,
                detail="Debes adjuntar un archivo CSV en el campo 'file'.",
            )
        raw_bytes = await upload.read()
        if not raw_bytes:
            raise HTTPException(status_code=422, detail="El archivo CSV está vacío.")
        try:
            text = raw_bytes.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = raw_bytes.decode("latin-1")
        try:
            df = pd.read_csv(io.StringIO(text))
        except Exception as exc:
            raise HTTPException(
                status_code=422,
                detail=f"No se pudo leer el CSV: {exc}",
            ) from exc
    elif "application/json" in content_type:
        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"JSON inválido: {exc}") from exc

        if isinstance(body, dict) and "customers" in body:
            items = body["customers"]
        elif isinstance(body, list):
            items = body
        else:
            raise HTTPException(
                status_code=422,
                detail="El cuerpo JSON debe ser una lista o un objeto con clave 'customers'.",
            )
        if not isinstance(items, list) or len(items) == 0:
            raise HTTPException(status_code=422, detail="La lista de clientes está vacía.")
        validated = []
        for idx, item in enumerate(items):
            try:
                validated.append(CustomerInput.model_validate(item).model_dump())
            except ValidationError as exc:
                raise HTTPException(
                    status_code=422,
                    detail=f"Cliente en posición {idx} inválido: {exc.errors()}",
                ) from exc
        df = pd.DataFrame(validated)
    else:
        raise HTTPException(
            status_code=415,
            detail="Usa multipart/form-data (campo 'file' CSV) o application/json.",
        )

    try:
        return get_predictor().predict_batch(df, max_rows_returned=500)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/roi-simulate")
def roi_simulate(payload: ROISimulationRequest):
    return get_predictor().simulate_roi(
        threshold=payload.threshold,
        offer_cost=payload.offer_cost,
        save_rate=payload.save_rate,
        retention_months=payload.retention_months,
    )


if APP_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(APP_DIR)), name="static")


@app.get("/")
def serve_index():
    index_path = APP_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Interfaz web no encontrada.")
    return FileResponse(str(index_path))
