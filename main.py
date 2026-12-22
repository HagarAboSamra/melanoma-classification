from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from routes.predict import router as predict_router

app = FastAPI(title="Melanoma classification")
app.include_router(predict_router)
# Mounted last so it does not shadow the API routes
app.mount("/", StaticFiles(directory=Path(__file__).parent / "static", html=True))