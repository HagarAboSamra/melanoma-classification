import io
from pathlib import Path

from fastapi import File, HTTPException, UploadFile
from PIL import Image

from helper.config import BASE_DIR, get_settings

ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}
MIN_SIDE = 64 

def valid_image(file: UploadFile = File(...)) -> Image.Image:
    limit = get_settings().max_file_mb * 1024 * 1024
    data = file.file.read(limit + 1)
    if not data:
        raise HTTPException(400, "The file is empty")
    if len(data) > limit:
        raise HTTPException(413, f"Image is larger than {get_settings().max_file_mb} MB")
    try:
        image = Image.open(io.BytesIO(data))
        if image.format not in ALLOWED_FORMATS:
            raise HTTPException(415, "Only JPEG, PNG and WEBP images are allowed")
        image = image.convert("RGB")  # decodes fully, so broken files fail here
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(400, "The file is not a valid image")
    if min(image.size) < MIN_SIDE:
        raise HTTPException(400, f"Image must be at least {MIN_SIDE}x{MIN_SIDE} pixels")
    return image


def valid_model_path(model_path: str) -> Path:
    root = (BASE_DIR / get_settings().models_dir).resolve()
    cleaned = model_path.strip().strip('"')
    if not cleaned or "\0" in cleaned:
        raise HTTPException(400, "model_path is empty or invalid")
    path = (BASE_DIR / cleaned).resolve()
    if not path.is_relative_to(root):
        raise HTTPException(400, f"The model must be inside {root.name}/")
    if path.suffix.lower() != ".pt2":
        raise HTTPException(400, "The model must be a .pt2 file")
    if not path.is_file():
        raise HTTPException(404, f"Model not found: {path.name}")
    return path