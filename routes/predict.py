from fastapi import APIRouter, Depends, Form, HTTPException
from PIL import Image

from helper.config import Settings, get_settings
from helper.model import predict_image
from .validators import valid_image, valid_model_path

from typing import Literal

from pydantic import BaseModel, Field


class Prediction(BaseModel):
    label: Literal["Benign", "Malignant"]
    malignant_probability: float = Field(ge=0, le=1)
    threshold: float = Field(ge=0, le=1)
    model: str

router = APIRouter(prefix="/predict", tags=["predict"])


@router.post("", response_model=Prediction)
def predict(image: Image.Image = Depends(valid_image),
            settings: Settings = Depends(get_settings)):
    try:
        path = valid_model_path(str(settings.best_model_path))
    except HTTPException as e:
        # A bad default model is a server problem, not the client's
        raise HTTPException(500, f"Server model is misconfigured: {e.detail}")
    return predict_image(image, path, settings.threshold)


@router.post("/custom", response_model=Prediction)
def predict_custom(image: Image.Image = Depends(valid_image),
                   model_path: str = Form(..., max_length=260),
                   threshold: float = Form(0.95, ge=0, le=1)):
    return predict_image(image, valid_model_path(model_path), threshold)