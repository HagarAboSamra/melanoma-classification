from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, UploadFile

from helper.config import Settings, get_settings
from helper.model import predict_image

router = APIRouter(prefix="/predict", tags=["predict"])


@router.post("")
def predict(file: UploadFile = File(...), settings: Settings = Depends(get_settings)):
    return predict_image(file, settings.best_model_path, settings.threshold)


@router.post("/custom")
def predict_custom(
    file: UploadFile = File(...),
    model_path: str = Form(...),
    threshold: float = Form(0.5, ge=0, le=1),
):
    return predict_image(file, Path(model_path.strip().strip('"')), threshold)