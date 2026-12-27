from functools import lru_cache
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms as T

from helper.config import get_settings


@lru_cache(maxsize=3)
def load_model(path: str, mtime: float):
    # mtime is part of the cache key, so a replaced file gets reloaded
    return torch.export.load(path).module()


def transform_image(image: Image.Image) -> torch.Tensor:
    size = get_settings().img_size
    steps = T.Compose([
        T.Resize((size, size)),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    return steps(image).unsqueeze(0)


def predict_image(image: Image.Image, path: Path, threshold: float) -> dict:
    batch = transform_image(image)
    model = load_model(str(path), path.stat().st_mtime)
    with torch.inference_mode():
        p = model(batch).softmax(1)[0, 1].item()
    return {
        "label": get_settings().class_names[int(p >= threshold)],
        "malignant_probability": p,
        "threshold": threshold,
        "model": path.name,
    }