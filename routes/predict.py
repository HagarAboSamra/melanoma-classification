import io, os
from functools import lru_cache
from pathlib import Path

import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from PIL import Image
from torch import nn
from torchvision import models, transforms as T

BASE = Path(__file__).resolve().parent
# Put your default model path here, or set the MODEL_PATH environment variable
DEFAULT_MODEL_PATH = os.getenv("MODEL_PATH", str(BASE / "best_efficientnet-b0 (1).pth"))
THRESHOLD = 0.193  # chosen on the validation set in final_notebook.ipynb
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
preprocess = T.Compose([T.Resize((224, 224)), T.ToTensor(),
                        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])


app = FastAPI(title="Melanoma classification")


@lru_cache(maxsize=3)
def load_model(path: str, mtime: float):
    model = models.efficientnet_b0()
    n = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(0.5), nn.Linear(n, 512), nn.BatchNorm1d(512),
        nn.GELU(), nn.Dropout(0.5), nn.Linear(512, 2))
    # weights_only blocks arbitrary code execution from untrusted files
    model.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True))
    return model.to(DEVICE).eval()


def run(file: UploadFile, model_path: str):
    path = Path(model_path.strip().strip('"')).expanduser()
    if path.suffix not in {".pth", ".pt"} or not path.is_file():
        raise HTTPException(400, f"Model file not found: {path}")
    try:
        model = load_model(str(path.resolve()), path.stat().st_mtime)
    except Exception as e:
        raise HTTPException(400, f"Could not load the model: {e}")
    try:
        image = Image.open(io.BytesIO(file.file.read())).convert("RGB")
    except Exception:
        raise HTTPException(400, "The uploaded file is not a valid image")
    with torch.inference_mode():
        p = model(preprocess(image).unsqueeze(0).to(DEVICE)).softmax(1)[0, 1].item()
    return {"label": "Malignant" if p >= THRESHOLD else "Benign",
            "malignant_probability": p, "threshold": THRESHOLD, "model": path.name}


@app.post("/predict")
def predict(file: UploadFile = File(...)):
    return run(file, DEFAULT_MODEL_PATH)


@app.post("/predict/custom")
def predict_custom(file: UploadFile = File(...), model_path: str = Form(...)):
    return run(file, model_path)


app.mount("/", StaticFiles(directory=BASE / "static", html=True))