"""
Application configuration.
Values can be overridden via environment variables.
"""
from pydantic_settings import BaseSettings
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    app_name: str = "Fuel Efficiency Prediction API"
    model_path: str = str(BASE_DIR / "fuel_model.pkl")
    meta_path:  str = str(BASE_DIR / "model_meta.json")
    debug: bool = False
    max_batch_size: int = 100

    class Config:
        env_file = ".env"


settings = Settings()
