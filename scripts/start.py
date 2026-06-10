"""
VisionEO Start Script.
Launches FastAPI backend and Gradio frontend in parallel.

Usage:
    python scripts/start.py
"""

import subprocess
import sys
import time
from pathlib import Path

import httpx
from loguru import logger


def wait_for_api(url: str, timeout: int = 60):
    logger.info(f"Waiting for API at {url}...")
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            r = httpx.get(f"{url}/health", timeout=2.0)
            if r.status_code == 200:
                logger.info("API is ready.")
                return True
        except Exception:
            pass
        time.sleep(2)
    logger.error("API did not start in time.")
    return False


def main():
    root = Path(__file__).parent.parent

    api_proc = subprocess.Popen(
        [
            sys.executable, "-m", "uvicorn",
            "src.backend.main:app",
            "--host", "0.0.0.0",
            "--port", "8000",
            "--reload",
        ],
        cwd=root,
    )

    if not wait_for_api("http://localhost:8000"):
        api_proc.terminate()
        sys.exit(1)

    ui_proc = subprocess.Popen(
        [sys.executable, "src/frontend/app.py"],
        cwd=root,
    )

    logger.info("VisionEO is running:")
    logger.info("  API  → http://localhost:8000")
    logger.info("  UI   → http://localhost:7860")
    logger.info("Press Ctrl+C to stop.")

    try:
        api_proc.wait()
        ui_proc.wait()
    except KeyboardInterrupt:
        logger.info("Stopping VisionEO...")
        api_proc.terminate()
        ui_proc.terminate()


if __name__ == "__main__":
    main()
