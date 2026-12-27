from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from helper.config import BASE_DIR
from routes import base, predict

app = FastAPI(title="Melanoma classification")
app.include_router(base.router)
app.include_router(predict.router)
# Mounted last so it does not shadow the API routes
app.mount("/", StaticFiles(directory=BASE_DIR / "static", html=True))



if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)