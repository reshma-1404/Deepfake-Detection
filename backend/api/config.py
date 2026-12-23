"""
backend/api/config.py
======================
Application settings for the FastAPI backend.

All values can be overridden via environment variables.
Pydantic's BaseSettings reads environment variables automatically,
so you can set, for example:

  DB_PATH=./custom.db uvicorn backend.api.main:app

without modifying this file.

Settings defined here:
  app_name         Human-readable name shown in /api/health
  app_version      Semver string
  debug            Enable/disable debug mode
  db_path          Path to the SQLite database file
  db_echo          Whether SQLAlchemy logs every SQL statement (dev only)
"""

import pathlib
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    API application settings with environment-variable override support.

    The default db_path places the database in the project root's
    models/ directory (alongside trained model artifacts).
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",          # ignore unknown env vars
        case_sensitive=False,
    )

    app_name:    str  = "Tri-Domain Deepfake Detector API"
    app_version: str  = "0.1.0"
    debug:       bool = False

    # SQLite database
    db_path: str = str(
        pathlib.Path(__file__).resolve().parent.parent.parent
        / "models"
        / "deepfake_api.db"
    )
    db_echo: bool = False   # True = log all SQL statements (noisy, dev only)


# Module-level singleton -- import this everywhere rather than re-instantiating.
settings = Settings()
