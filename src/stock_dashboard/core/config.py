from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    app_title: str = "Stock Market Analytics"
    app_version: str = "1.0.0"
    cache_ttl_seconds: int = 300
    default_period: str = "1y"
    default_interval: str = "1d"
    prediction_days: int = 30
    log_level: str = "INFO"

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
