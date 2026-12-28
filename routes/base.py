from fastapi import APIRouter, Depends

from helper.config import Settings, get_settings

router = APIRouter(prefix="/api", tags=["base"])


@router.get("/health")
def health(settings: Settings = Depends(get_settings)):
    return {"status": "ok", "default_model": settings.best_model_path.name}