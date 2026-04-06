import logging
from pathlib import Path

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    openai_api_key: str = ""
    ra_db_path: str = str(Path.home() / ".research-assistant" / "ra.db")
    kb_db_path: str = str(Path.home() / ".knowledge-base" / "kb.db")
    chroma_persist_dir: str = str(Path.home() / ".knowledge-base" / "chroma")
    embedding_model: str = "text-embedding-3-small"
    embedding_dimensions: int = 1536
    chunk_size: int = 500
    chunk_overlap: int = 50
    chunk_tolerance: int = 50
    youtube_api_key: str = ""
    log_level: str = "INFO"

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


_settings: Settings | None = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings


def setup_logging(settings: Settings | None = None) -> None:
    if settings is None:
        settings = get_settings()
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
