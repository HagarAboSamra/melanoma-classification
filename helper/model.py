import io
from functools import lru_cache
from pathlib import Path

import torch
from fastapi import HTTPException, UploadFile
from PIL import Image
from torchvision import transforms as T

from helper.config import BASE_DIR, get_settings


@lru_cache(maxsize=3)
def load_model(path: str, mtime: float):
    return torch.export.load(path).module()


def transform_image(data: bytes) -> torch.Tensor:
    size = get_settings().img_size
    steps = T.Compose([
        T.Resize((size, size)),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    try:
        image = Image.open(io.BytesIO(data)).convert("RGB")
    except Exception:
        raise HTTPException(400, "The uploaded file is not a valid image")
    return steps(image).unsqueeze(0)


def predict_image(file: UploadFile, model_path: Path, threshold: float) -> dict:
    settings = get_settings()
    root = (BASE_DIR / settings.models_dir).resolve()
    path = (BASE_DIR / model_path).resolve()
    # Only models inside MODELS_DIR can be loaded
    if not path.is_relative_to(root) or path.suffix != ".pt2" or not path.is_file():
        raise HTTPException(400, f"Model must be an existing .pt2 file inside {root}")
    batch = transform_image(file.file.read())
    try:
        model = load_model(str(path), path.stat().st_mtime)
        with torch.inference_mode():
            p = model(batch).softmax(1)[0, 1].item()
    except Exception as e:
        raise HTTPException(400, f"Could not run the model: {e}")
    return {"label": settings.class_names[int(p >= threshold)],
            "malignant_probability": p, "threshold": threshold, "model": path.name}