from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# helper/config.py -> project root
BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    models_dir: Path = Path("models")
    # Used by the default classification only
    best_model_path: Path = Path("models/best_model.pt2")
    threshold: float = Field(0.193, ge=0, le=1)
    # Used by every model
    img_size: int = Field(224, ge=32, le=1024)
    max_file_mb: int = Field(10, gt=0)
    class_names: list[str] = ["Benign", "Malignant"]


@lru_cache
def get_settings() -> Settings:
    return Settings()