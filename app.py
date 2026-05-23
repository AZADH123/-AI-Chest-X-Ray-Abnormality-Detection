"""
app.py
───────
Root entry point for the AI Chest X-Ray Abnormality Detection System.

Usage:
    # Start API server:
    python app.py

    # Start Streamlit UI (alternative):
    python app.py --ui streamlit

    # Start both (separate processes):
    python app.py --both
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))


def start_api():
    """Launch FastAPI backend with uvicorn."""
    from backend.core.config import settings
    import uvicorn

    print(f"\n{'='*60}")
    print("  AI Chest X-Ray Abnormality Detection System")
    print(f"  API: http://{settings.API_HOST}:{settings.API_PORT}")
    print(f"  Docs: http://{settings.API_HOST}:{settings.API_PORT}/docs")
    print(f"{'='*60}\n")

    uvicorn.run(
        "backend.main:app",
        host    = settings.API_HOST,
        port    = settings.API_PORT,
        reload  = settings.API_RELOAD,
        log_level = settings.LOG_LEVEL.lower(),
    )


def start_streamlit():
    """Launch Streamlit UI."""
    streamlit_path = PROJECT_ROOT / "frontend" / "streamlit_app.py"
    if not streamlit_path.exists():
        print(f"Streamlit app not found: {streamlit_path}")
        sys.exit(1)

    subprocess.run([
        sys.executable, "-m", "streamlit", "run",
        str(streamlit_path),
        "--server.port", "8501",
        "--server.address", "127.0.0.1",
        "--browser.gatherUsageStats", "false",
    ])


def start_both():
    """Start API and Streamlit in separate processes."""
    import multiprocessing

    api_proc = multiprocessing.Process(target=start_api)
    ui_proc  = multiprocessing.Process(target=start_streamlit)

    api_proc.start()
    ui_proc.start()

    try:
        api_proc.join()
        ui_proc.join()
    except KeyboardInterrupt:
        print("\nShutting down...")
        api_proc.terminate()
        ui_proc.terminate()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="AI Chest X-Ray Detection System — Entry Point")
    ap.add_argument(
        "--mode",
        choices=["api", "streamlit", "both"],
        default="api",
        help="Launch mode: api (default), streamlit, or both",
    )
    args = ap.parse_args()

    if args.mode == "api":
        start_api()
    elif args.mode == "streamlit":
        start_streamlit()
    elif args.mode == "both":
        start_both()
