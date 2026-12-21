"""Lanzador multiplataforma para la plataforma web de Customer Churn.

Uso:
    python run_app.py [--port 8000] [--host 127.0.0.1] [--no-browser] [--retrain]
"""

import argparse
import threading
import time
import webbrowser

import uvicorn

from src.config import MODEL_PATH


def _open_browser_later(url: str, delay: float = 1.2) -> None:
    time.sleep(delay)
    try:
        webbrowser.open(url)
    except Exception:
        pass


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inicia la interfaz web y API REST de Telecom Customer Churn."
    )
    parser.add_argument("--host", default="127.0.0.1", help="Host de escucha (por defecto 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Puerto HTTP (por defecto 8000)")
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="No abrir automáticamente el navegador.",
    )
    parser.add_argument(
        "--retrain",
        action="store_true",
        help="Reentrenar el modelo antes de arrancar el servidor.",
    )
    args = parser.parse_args()

    if args.retrain or not MODEL_PATH.exists():
        print("Entrenando pipeline de Customer Churn...")
        from src.train import main as train_main

        train_main()

    url = f"http://{args.host}:{args.port}"
    print(f"Iniciando Telecom Customer Churn Studio en {url}")
    if not args.no_browser:
        threading.Thread(target=_open_browser_later, args=(url,), daemon=True).start()

    uvicorn.run("src.api.app:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
