"""Lanzador multiplataforma para la plataforma web de Customer Churn.

Uso:
    python run_app.py [--port 8000] [--host 127.0.0.1] [--no-browser] [--retrain]
"""

import argparse
import os
import socket
import threading
import time
import warnings
import webbrowser
from pathlib import Path
from typing import Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import joblib
import uvicorn
from sklearn.exceptions import InconsistentVersionWarning

from src.config import MODEL_PATH


def _check_model_compatible(model_path: Path = MODEL_PATH) -> Tuple[bool, str]:
    """Comprueba que el modelo exista y sea compatible con el entorno local actual."""
    if not model_path.exists():
        return False, "no existe el archivo de modelo"
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", InconsistentVersionWarning)
            joblib.load(model_path)
        return True, ""
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def _open_browser_when_ready(
    host: str,
    port: int,
    url: str,
    stop_event: threading.Event,
    timeout: float = 45.0,
) -> None:
    """Espera a que el puerto HTTP acepte conexiones antes de abrir el navegador."""
    deadline = time.monotonic() + timeout
    connect_host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    while not stop_event.is_set() and time.monotonic() < deadline:
        try:
            with socket.create_connection((connect_host, port), timeout=0.5):
                if not stop_event.is_set():
                    try:
                        webbrowser.open(url)
                    except Exception:
                        pass
                return
        except OSError:
            stop_event.wait(0.25)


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

    should_train = args.retrain
    if not should_train:
        ok, reason = _check_model_compatible(MODEL_PATH)
        if not ok:
            print(
                "El modelo guardado no es compatible con tu entorno local "
                f"({reason}).\nReentrenando automáticamente en tu máquina una sola vez..."
            )
            should_train = True

    if should_train:
        print("Entrenando pipeline de Customer Churn...")
        from src.train import main as train_main

        train_main()

    url = f"http://{args.host}:{args.port}"
    print(f"Iniciando Telecom Customer Churn Studio en {url}")
    stop_event = threading.Event()
    if not args.no_browser:
        threading.Thread(
            target=_open_browser_when_ready,
            args=(args.host, args.port, url, stop_event),
            daemon=True,
        ).start()

    try:
        uvicorn.run("src.api.app:app", host=args.host, port=args.port, reload=False)
    finally:
        stop_event.set()


if __name__ == "__main__":
    main()
