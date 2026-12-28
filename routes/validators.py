import io
from pathlib import Path

from fastapi import File, Form, HTTPException, UploadFile
from PIL import Image, ImageOps

from helper.config import BASE_DIR, get_settings

ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}
MIN_SIDE = 64


def valid_image(file: UploadFile = File(...)) -> Image.Image:
    max_mb = get_settings().max_file_mb
    limit = max_mb * 1024 * 1024
    data = file.file.read(limit + 1)
    if not data:
        raise HTTPException(400, "The file is empty")
    if len(data) > limit:
        raise HTTPException(413, f"Image is larger than {max_mb} MB")
    try:
        image = Image.open(io.BytesIO(data))
        image_format = image.format
        # Respect phone rotation, and decode fully so broken files fail here
        image = ImageOps.exif_transpose(image).convert("RGB")
    except Exception:
        raise HTTPException(400, "The file is not a valid image")
    if image_format not in ALLOWED_FORMATS:
        raise HTTPException(415, "Only JPEG, PNG and WEBP images are allowed")
    if min(image.size) < MIN_SIDE:
        raise HTTPException(400, f"Image must be at least {MIN_SIDE}x{MIN_SIDE} pixels")
    return image


def resolve_model_path(model_path: str) -> Path:
    """Accepts 'x.pt2', 'models/x.pt2' or a full path inside MODELS_DIR."""
    models_dir = get_settings().models_dir
    root = (BASE_DIR / models_dir).resolve()
    cleaned = model_path.strip().strip("\"'")
    if not cleaned or "\0" in cleaned:
        raise HTTPException(400, "model_path is empty or invalid")
    candidate = Path(cleaned)
    if len(candidate.parts) == 1:  # file name only
        candidate = models_dir / candidate
    path = (BASE_DIR / candidate).resolve()
    if not path.is_relative_to(root):
        raise HTTPException(400, f"The model must be inside {root.name}/")
    if path.suffix.lower() != ".pt2":
        raise HTTPException(400, "The model must be a .pt2 file")
    if not path.is_file():
        raise HTTPException(404, f"Model not found: {path.name}")
    return path


def valid_model_path(model_path: str = Form(..., max_length=260)) -> Path:
    return resolve_model_path(model_path)


def default_model_path() -> Path:
    try:
        return resolve_model_path(str(get_settings().best_model_path))
    except HTTPException as e:
        # A bad default model is a server problem, not the client's
        raise HTTPException(500, f"Server model is misconfigured: {e.detail}")