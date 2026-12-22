# Telecom Customer Churn Prediction · Churn Studio

[![CI](https://github.com/kokeator/customer_churn/actions/workflows/ci.yml/badge.svg)](https://github.com/kokeator/customer_churn/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-0E5A6D.svg)](LICENSE)

Plataforma completa de **Machine Learning y analítica de retención** sobre el dataset **IBM Telco Customer Churn** (7.043 clientes, 21 columnas, tasa base de abandono del **26,54 %**). Incluye un *pipeline* sin fuga de información (*leakage-free*), ingeniería de variables de dominio, benchmark multi-modelo calibrado, optimización de umbral por beneficio neto (ROI), explicabilidad global (*permutation importance*) y local (*Shapley* aditivo exacto), validación estadística de las 5 hipótesis del EDA, API REST con FastAPI y una interfaz web visual interactiva (**Churn Studio**).

## Interfaz visual · Churn Studio

| Resumen Ejecutivo | Simulador Individual y Shapley |
| :---: | :---: |
| ![Resumen Ejecutivo](docs/images/01-resumen-ejecutivo.png) | ![Simulador Individual](docs/images/02-simulador-shapley.png) |

| Optimización de Umbral y ROI |
| :---: |
| ![Umbral y ROI](docs/images/03-umbral-roi.png) |

---

## Resultados verificados (Test Holdout · n = 1.409)

Todos los modelos, el ajuste de hiperparámetros, la evaluación de calibración (Platt scaling) y la selección de umbrales se realizaron **exclusivamente sobre `X_train` (5.634 clientes)** mediante validación cruzada estratificada de 5 particiones (`StratifiedKFold`, `random_state=42`). El conjunto de test se evaluó **una sola vez**.

### Benchmark en Validación Cruzada 5-fold (`X_train`)

| Modelo | Average Precision (CV) | ROC-AUC (CV) | F1 (0,50) | Precision | Recall | Brier Score ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ensemble Calibrado (Soft Voting) ★** | **0,6691 ± 0,018** | **0,8501** | 0,589 | 0,670 | 0,526 | **0,1334** |
| XGBoost (Tuned) | 0,6672 ± 0,021 | 0,8498 | 0,582 | 0,665 | 0,518 | 0,1336 |
| LightGBM (Tuned) | 0,6663 ± 0,024 | 0,8486 | 0,580 | 0,661 | 0,516 | 0,1342 |
| Regresión Logística (Feature Eng.) | 0,6626 ± 0,016 | 0,8471 | 0,592 | 0,671 | 0,531 | 0,1345 |
| Regresión Logística (Raw) | 0,6615 ± 0,019 | 0,8461 | 0,592 | 0,652 | 0,544 | 0,1351 |
| Random Forest (Tuned) | 0,6612 ± 0,021 | 0,8450 | 0,572 | 0,661 | 0,504 | 0,1356 |
| HistGradientBoosting (Tuned) | 0,6565 ± 0,024 | 0,8445 | 0,580 | 0,660 | 0,518 | 0,1358 |
| Dummy (Baseline) | 0,2654 ± 0,000 | 0,5000 | 0,000 | 0,000 | 0,000 | 0,1949 |

*Nota:* el campeón combina `Regresión Logística (Feature Eng.)`, `XGBoost (Tuned)` y `LightGBM (Tuned)` con pesos `[2, 2, 1]`. Se evaluó además calibración sigmoide (*Platt scaling* en CV=5), pero el ensemble sin reescalar ya presentaba mejor calibración natural (`Brier = 0,1334` en CV; `ECE = 0,0205` en test). Los valores exactos de todas las métricas se encuentran en [`reports/model_cv_results.csv`](reports/model_cv_results.csv).

### Rendimiento en Test Holdout (`X_test`, n = 1.409)

| Configuración | Umbral | Precision | Recall | F1 | ROC-AUC | Average Precision | Brier ↓ | ECE ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Estándar | 0,500 | 0,6736 | 0,5187 | 0,5861 | **0,8494** | **0,6648** | **0,1342** | **0,0205** |
| Óptimo F1 (OOF) | 0,350 | 0,5754 | 0,7139 | **0,6372** | 0,8494 | 0,6648 | 0,1342 | 0,0205 |
| Óptimo ROI (OOF) | 0,175 | 0,4629 | **0,8850** | 0,6079 | 0,8494 | 0,6648 | 0,1342 | 0,0205 |

- **Capacidad de priorización (Lift):** el decil de mayor riesgo (**D1**) concentra una tasa real de abandono del **74,47 %** (**Lift 2,81×** frente al azar). El **Top 20 %** de la cartera captura el **50,53 %** de todos los abandonos reales.
- **Impacto de negocio ilustrativo** (umbral óptimo OOF `0,175`; coste de oferta `$40`, tasa de éxito `30 %`, horizonte `12 meses`): 331 TP / 384 FP / 43 FN / 651 TN, **ingreso protegido `$88.445`**, coste `$28.600`, **beneficio neto `$59.845`** (**ROI 209,3 %**).
- **Mejora frente al baseline (`02_model_training.ipynb`):** Average Precision sube de **0,633** a **0,665** (+0,032), ROC-AUC sube de **0,842** a **0,849** y F1 (óptimo OOF) sube de **0,614** a **0,637**.

---

## Validación de las 5 hipótesis del EDA (`01_exploratory_data_analysis.ipynb`)

| ID | Hipótesis | Veredicto | Evidencia principal |
| :---: | :--- | :--- | :--- |
| **H1** | Riesgo concentrado en el primer año con independencia del contrato | **Parcialmente confirmada** | En contrato mensual: 51,4 % (≤12m) vs 33,5 % (>12m, RR 1,53×). En anual (10,5 % vs 11,3 %) y bienal (0,0 % vs 3,0 %) el contrato protege el primer año. |
| **H2** | Mayor abandono en fibra óptica debido solo al precio | **Refutada (efecto propio)** | Incluso controlando por precio mensual, antigüedad, contrato y servicios, fibra óptica mantiene un *odds ratio* de **1,72×** frente a DSL. |
| **H3** | Seguridad online y soporte técnico se asocian a menor riesgo | **Confirmada (asociación)** | En cohorte crítica (mensual ≤12m): seguridad online **38,6 % vs 61,7 %** (OR **0,61×**); soporte técnico **42,8 % vs 61,0 %** (OR **0,66×**). |
| **H4** | Brecha entre cheque electrónico y pago automático persiste por contrato | **Confirmada** | +20,2 pp (mensual), +8,4 pp (anual) y +4,9 pp (bienal). *Odds ratio* controlado: **1,48×**. |
| **H5** | El género no aporta capacidad predictiva | **Confirmada** | χ² = **0,484** (*p* = **0,487**). En CV 5-fold, eliminar `gender` produce Δ AP = **0,0000** y Δ ROC-AUC = **+0,0000**. |

---

## Arquitectura del proyecto

```text
customer_churn/
├── app/                         # Interfaz web editorial (HTML5, CSS3, Vanilla JS + SVG)
│   ├── index.html               # 5 vistas: Resumen, Simulador, Batch, Modelos/Hipótesis, ROI
│   ├── styles.css               # Sistema de diseño claro y responsivo
│   └── app.js                   # Gráficos SVG interactivos, Shapley, What-If y batch CSV
├── models/                      # Artefactos entrenados (ligeros, listos para servir)
│   ├── churn_model.joblib       # Pipeline campeón entrenado (0,25 MB)
│   ├── model_metadata.json      # Métricas CV/test, curvas, lift, segmentos y umbrales
│   ├── shap_background.json     # Muestra estratificada (30 filas) para Shapley local
│   └── portfolio_scored.json    # 1.409 clientes holdout puntuados
├── notebooks/
│   ├── 01_exploratory_data_analysis.ipynb
│   ├── 02_model_training.ipynb
│   └── 03_advanced_modeling_and_business_impact.ipynb
├── reports/                     # Tablas CSV y JSON reproducibles
│   ├── decile_lift.csv
│   ├── hypotheses_analysis.json
│   ├── model_cv_results.csv
│   ├── model_test_metrics.csv
│   └── permutation_importance.csv
├── src/
│   ├── api/                     # FastAPI (REST + estáticos)
│   │   ├── app.py
│   │   └── schemas.py
│   ├── business.py              # Niveles de riesgo, ROI, optimización OOF y Lift
│   ├── config.py                # Rutas, esquema, etiquetas ES y supuestos por defecto
│   ├── data.py                  # Auto-descarga IBM Telco y limpieza segura pandas 3.x
│   ├── explain.py               # Permutation importance, Shapley exacto y What-If
│   ├── features.py              # TelcoFeatureEngineer + ColumnTransformer sin leakage
│   ├── hypotheses.py            # Pruebas estadísticas para H1–H5
│   ├── inference.py             # Servicio ChurnPredictor para API y CLI
│   ├── predict.py               # CLI de inferencia batch CSV
│   └── train.py                 # Benchmark, tuning, calibración y exportación
├── tests/                       # Pruebas unitarias y de integración (pytest)
├── pyproject.toml
├── requirements.txt             # Dependencias multiplataforma limpias en UTF-8
└── run_app.py                   # Lanzador de Churn Studio
```

---

## Puesta en marcha en local (Windows PowerShell · `Escritorio/customer-churn`)

```powershell
# 1. Ir a tu carpeta del proyecto y actualizar cambios
cd "$env:USERPROFILE\Desktop\customer-churn"
git fetch origin
git checkout feat/complete-churn-platform   # o main una vez fusionado el PR
git pull

# 2. Crear o activar entorno virtual e instalar dependencias limpias
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 3. Lanzar la interfaz web Churn Studio (abre http://127.0.0.1:8000)
python run_app.py
```

### Comandos útiles (CLI)

```powershell
# Reentrenar todo el pipeline y regenerar modelos/reportes (descarga el CSV si falta)
python -m src.train

# Puntuar un CSV propio desde terminal
python -m src.predict --input clientes.csv --output predicciones.csv

# Ejecutar la suite completa de tests
pytest -v
```

---

## Endpoints de la API REST (FastAPI)

Documentación interactiva automática disponible en `http://127.0.0.1:8000/docs` al iniciar el servidor.

| Método | Ruta | Descripción |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Estado del servicio, modelo activo y versión |
| `GET` | `/api/overview` | KPIs, segmentos, tabla Lift por deciles y puntos scatter |
| `GET` | `/api/model/metrics` | Benchmark CV (8 modelos), métricas test, curvas PR/ROC/Calibración e importancia |
| `GET` | `/api/hypotheses` | Resultados estadísticos y veredictos de H1–H5 |
| `GET` | `/api/portfolio` | Cartera holdout filtrable por riesgo, contrato, internet o ID |
| `GET` | `/api/portfolio/sample-csv` | Descarga un CSV válido de ejemplo (500 clientes) |
| `POST` | `/api/predict` | Predicción individual calibrada + Shapley local + escenarios *What-If* |
| `POST` | `/api/predict/batch` | Scoring masivo aceptando CSV (`multipart/form-data`) o JSON |
| `POST` | `/api/roi-simulate` | Simulación dinámica de matriz de confusión, beneficio neto y ROI |

---

## Limitaciones y nota metodológica

- El dataset **IBM Telco Customer Churn** es público, estático y sintético: no captura series temporales, competencia ni estacionalidad real.
- Los valores **Shapley**, *odds ratios* y escenarios **«¿Qué pasaría si…?»** muestran asociaciones predictivas aprendidas por el modelo; **no demuestran causalidad** ni garantizan que aplicar una oferta retenga realmente a un cliente. Para medir impacto causal real en producción se requeriría un experimento A/B (*uplift modeling*).
