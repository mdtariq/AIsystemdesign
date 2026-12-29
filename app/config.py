"""
All settings live here, in ONE place.

Values come from environment variables or the .env file in the project root.
No other module reads os.environ directly. They all do:

    from app.config import get_settings
    settings = get_settings()
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[1]  # the project folder


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ROOT / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    app_name: str = "DocuMind"

    # ---- Chat: the local `claude -p` CLI (uses the CLI's own login, no API key) ----
    llm_model: str = "haiku"  # alias ("haiku") or full model name
    temperature: float = 0.0  # the CLI has no temperature flag; kept for the model's signature
    llm_timeout: float = 120.0  # seconds per call
    claude_path: str = "claude"

    # ---- Embeddings: a local Hugging Face model (downloaded once, no API key) ----
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # ---- Vector store (Chroma, saved on disk) ----
    chroma_path: str = "storage/chroma"  # relative to the project folder
    collection_name: str = "documind"

    # ---- Ingestion ----
    # How documents are cut into chunks: "fixed", "recursive" or "markdown" (by section).
    chunk_strategy: Literal["fixed", "recursive", "markdown"] = "markdown"
    chunk_size: int = 800  # max characters per chunk
    chunk_overlap: int = 150  # characters shared by neighbouring chunks

    # ---- Retrieval ----
    top_k: int = 4  # chunks retrieved per question


@lru_cache
def get_settings() -> Settings:
    """Create the settings once and reuse them everywhere (cached)."""
    return Settings()
