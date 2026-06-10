"""
VisionEO Setup Script.
Downloads Phi-3 Vision base model and SigLIP encoder for local use.

Usage:
    python scripts/setup.py
"""

import os
import sys
from pathlib import Path

from loguru import logger

MODELS_DIR = Path("models")
DATA_DIR = Path("data/raw")
LOGS_DIR = Path("logs")

# Phi-3.5 Vision GGUF — abetlen/Phi-3.5-vision-instruct-gguf
PHI35_REPO = "abetlen/Phi-3.5-vision-instruct-gguf"
PHI35_GGUF = "Phi-3.5-3.8B-vision-instruct-Q8_0.gguf"
PHI35_MMPROJ = "Phi-3.5-3.8B-vision-instruct-mmproj-F16.gguf"


def create_dirs():
    for d in [MODELS_DIR, DATA_DIR, LOGS_DIR, Path("data/processed"), Path("data/labels")]:
        d.mkdir(parents=True, exist_ok=True)
    logger.info("Directories created.")


def download_phi35_gguf():
    """Download Phi-3.5 Vision GGUF + mmproj via huggingface_hub."""
    gguf_path = MODELS_DIR / PHI35_GGUF
    mmproj_path = MODELS_DIR / PHI35_MMPROJ

    if gguf_path.exists() and mmproj_path.exists():
        logger.info("Model files already exist. Skipping download.")
        return

    logger.info(f"Downloading Phi-3.5 Vision GGUF (~4.1GB) + mmproj (~600MB)...")
    logger.info("This will take 10–30 minutes depending on your connection.")

    from huggingface_hub import hf_hub_download
    for filename in [PHI35_GGUF, PHI35_MMPROJ]:
        dest = MODELS_DIR / filename
        if dest.exists():
            logger.info(f"Already exists: {filename}")
            continue
        logger.info(f"Downloading {filename}...")
        hf_hub_download(
            repo_id=PHI35_REPO,
            filename=filename,
            local_dir=str(MODELS_DIR),
        )
        logger.info(f"Downloaded: {filename}")


def create_env_file():
    env_path = Path("configs/.env")
    if env_path.exists():
        return
    import shutil
    shutil.copy("configs/.env.example", env_path)
    logger.info("Created configs/.env from example. Edit as needed.")


def main():
    logger.info("=== VisionEO Setup ===")
    create_dirs()
    create_env_file()
    download_phi35_gguf()
    logger.info("Setup complete. Run: python scripts/start.py")


if __name__ == "__main__":
    main()
