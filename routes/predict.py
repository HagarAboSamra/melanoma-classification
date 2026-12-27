from pathlib import Path

from fastapi import APIRouter, Depends, Form, HTTPException
from PIL import Image
from pydantic import BaseModel, Field

from helper.config import Settings, get_settings
from helper.model import predict_image
from .validators import default_model_path, valid_image, valid_model_path


class Prediction(BaseModel):
    label: str
    malignant_probability: float = Field(ge=0, le=1)
    threshold: float = Field(ge=0, le=1)
    model: str


router = APIRouter(prefix="/predict", tags=["predict"])


def run(image: Image.Image, path: Path, threshold: float, error_code: int) -> dict:
    try:
        return predict_image(image, path, threshold)
    except Exception as e:
        raise HTTPException(error_code, f"Could not run the model: {e}")


@router.post("", response_model=Prediction)
def predict(image: Image.Image = Depends(valid_image),
            path: Path = Depends(default_model_path),
            settings: Settings = Depends(get_settings)):
    """Image only: best model and its threshold from .env."""
    return run(image, path, settings.threshold, 500)


@router.post("/custom", response_model=Prediction)
def predict_custom(image: Image.Image = Depends(valid_image),
                   path: Path = Depends(valid_model_path),
                   threshold: float = Form(0.5, ge=0, le=1)):
    """Image + a model from MODELS_DIR, with its own threshold."""
    return run(image, path, threshold, 400)