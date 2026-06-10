"""
Image preprocessing utilities for VisionEO.
Handles TIFF, PNG, JPG satellite images → normalized tensor for SigLIP.
"""

import io
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

# TIFF support via rasterio (handles multi-band satellite data)
try:
    import rasterio
    from rasterio.enums import ColorInterp
    RASTERIO_AVAILABLE = True
except ImportError:
    RASTERIO_AVAILABLE = False

SUPPORTED_FORMATS = {".tiff", ".tif", ".png", ".jpg", ".jpeg"}
TARGET_SIZE = (384, 384)

# SigLIP normalization (ImageNet stats)
_normalize = transforms.Normalize(
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225],
)
_to_tensor = transforms.Compose([
    transforms.Resize(TARGET_SIZE),
    transforms.ToTensor(),
    _normalize,
])


def load_image(source: bytes | str | Path) -> Image.Image:
    """Load image from bytes, file path, or Path object → PIL RGB image."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        if path.suffix.lower() in {".tiff", ".tif"} and RASTERIO_AVAILABLE:
            return _load_tiff(path)
        return Image.open(path).convert("RGB")

    # bytes input
    img = Image.open(io.BytesIO(source))
    return img.convert("RGB")


def _load_tiff(path: Path) -> Image.Image:
    """
    Load multi-band TIFF (e.g. Resourcesat LISS-III).
    Extracts RGB bands; falls back to first 3 bands if no RGB tag.
    """
    with rasterio.open(path) as src:
        color_interps = src.colorinterp
        rgb_indices = [
            i + 1 for i, ci in enumerate(color_interps)
            if ci in (ColorInterp.red, ColorInterp.green, ColorInterp.blue)
        ]
        bands = rgb_indices if len(rgb_indices) == 3 else [1, 2, 3]
        data = src.read(bands)  # shape: [3, H, W]

    # Normalize each band to 0–255
    data = data.astype(np.float32)
    for i in range(3):
        band_min, band_max = data[i].min(), data[i].max()
        if band_max > band_min:
            data[i] = (data[i] - band_min) / (band_max - band_min) * 255
    data = data.astype(np.uint8)

    rgb = np.transpose(data, (1, 2, 0))  # [H, W, 3]
    return Image.fromarray(rgb, mode="RGB")


def preprocess(image: Image.Image) -> torch.Tensor:
    """
    Preprocess PIL image → normalized tensor ready for SigLIP encoder.
    Returns shape: [1, 3, 384, 384]
    """
    return _to_tensor(image).unsqueeze(0)


def validate_image_bytes(data: bytes) -> tuple[bool, str]:
    """Validate uploaded image bytes. Returns (is_valid, error_message)."""
    if len(data) > 50 * 1024 * 1024:
        return False, "Image exceeds 50MB size limit."
    try:
        img = Image.open(io.BytesIO(data))
        ext = f".{img.format.lower()}" if img.format else ""
        if ext not in SUPPORTED_FORMATS:
            return False, f"Unsupported format '{img.format}'. Use TIFF, PNG, or JPG."
        return True, ""
    except Exception as e:
        return False, f"Invalid image file: {e}"
