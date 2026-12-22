from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from helper.config import BASE_DIR
from routes import base, predict

app = FastAPI(title="Melanoma classification")
app.include_router(base.router)
app.include_router(predict.router)
# Mounted last so it does not shadow the API routes
app.mount("/", StaticFiles(directory=BASE_DIR / "static", html=True))