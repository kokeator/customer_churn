"""CLI para puntuar un archivo CSV con el modelo entrenado de Customer Churn.

Uso:
    python -m src.predict --input clientes.csv --output predicciones.csv
"""

import argparse
from pathlib import Path

import pandas as pd

from src.inference import ChurnPredictor


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Puntúa un CSV con formato IBM Telco Customer Churn."
    )
    parser.add_argument("--input", "-i", required=True, help="Ruta del CSV de entrada.")
    parser.add_argument(
        "--output",
        "-o",
        default="predictions.csv",
        help="Ruta del CSV de salida con probabilidades y nivel de riesgo.",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"No existe el archivo de entrada: {input_path}")

    df = pd.read_csv(input_path)
    predictor = ChurnPredictor()
    batch = predictor.predict_batch(df, max_rows_returned=len(df))

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(batch["csv_content"], encoding="utf-8")

    print(f"Clientes puntuados: {batch['total_customers']}")
    print(f"Probabilidad media de abandono: {batch['avg_probability_pct']:.2f}%")
    print(f"Distribución de riesgo: {batch['risk_tier_counts']}")
    print(f"Ingreso mensual en riesgo: ${batch['total_monthly_revenue_at_risk']:,.2f}")
    print(f"Guardado en: {out_path.resolve()}")


if __name__ == "__main__":
    main()
