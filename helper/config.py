from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=BASE_DIR / ".env", protected_namespaces=())

    models_dir: Path = Path("models")
    best_model_path: Path = Path("models/best_model.pt2")
    threshold: float = 0.193
    img_size: int = 112
    class_names: list[str] = ["Benign", "Malignant"]


@lru_cache
def get_settings() -> Settings:
    return Settings()