"""Application settings and startup configuration validation.

Loads environment variables from .env file using an absolute path relative to
the project root, provides strongly typed settings via Pydantic, cleans/sanitizes
credentials (stripping whitespace and surrounding quotes), and validates external
tools with actionable diagnostics.
"""

import os
import shutil
from functools import lru_cache
from pathlib import Path
from typing import List, Literal

from dotenv import load_dotenv
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from backend.app.exceptions import ConfigurationError

# Resolve absolute path to project root (parent of backend/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
ENV_FILE_PATH = PROJECT_ROOT / ".env"

# Explicitly load .env with absolute path so it resolves regardless of current working directory
load_dotenv(dotenv_path=ENV_FILE_PATH, override=True)


def get_project_root() -> Path:
    """Returns the absolute path to the project root directory."""
    return PROJECT_ROOT


def get_env_file_path() -> Path:
    """Returns the absolute path to the targeted .env file."""
    return ENV_FILE_PATH


class Settings(BaseSettings):
    """Runtime configuration schema validated via Pydantic."""

    model_config = SettingsConfigDict(
        env_file=str(ENV_FILE_PATH),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Gemini LLM Configuration
    gemini_api_key: str = Field(
        default="",
        alias="GEMINI_API_KEY",
        description="Google Gemini API Key from Google AI Studio",
    )
    gemini_model: str = Field(
        default="gemini-3.5-flash",
        alias="GEMINI_MODEL",
        description="Model identifier — run backend/list_models.py to see all models available for your key",
    )
    gemini_fallback_models_raw: str = Field(
        default="gemini-3.5-flash-lite,gemini-3.6-flash,gemini-flash-lite-latest",
        alias="GEMINI_FALLBACK_MODELS",
        description="Comma-separated fallback model names to try on 503 service unavailable errors",
    )

    # Retrieval Configuration
    retrieval_relevance_threshold: float = Field(
        default=0.35,
        alias="RETRIEVAL_RELEVANCE_THRESHOLD",
        description="Minimum normalized similarity score threshold for retrieved chunks",
    )

    # Storage and Vector DB Configuration
    chroma_persist_directory: Path = Field(
        default=PROJECT_ROOT / "data" / "chroma_db",
        alias="CHROMA_PERSIST_DIRECTORY",
        description="Local directory for persistent ChromaDB vector store",
    )
    upload_directory: Path = Field(
        default=PROJECT_ROOT / "data" / "uploads",
        alias="UPLOAD_DIRECTORY",
        description="Local directory where uploaded documents are stored",
    )
    max_upload_size_mb: int = Field(
        default=10,
        alias="MAX_UPLOAD_SIZE_MB",
        description="Maximum allowed file size in Megabytes",
    )

    # Tesseract OCR Configuration
    tesseract_cmd: str | None = Field(
        default=None,
        alias="TESSERACT_CMD",
        description="Path to tesseract binary. If None, auto-detected from PATH or standard Windows locations",
    )

    # Embeddings Configuration
    embedding_provider: Literal["gemini", "local"] = Field(
        default="local",
        alias="EMBEDDING_PROVIDER",
        description="Provider for embeddings: 'gemini' or 'local'",
    )
    embedding_model: str = Field(
        default="all-MiniLM-L6-v2",
        alias="EMBEDDING_MODEL",
        description="Embedding model name (e.g. 'all-MiniLM-L6-v2' for local or 'models/text-embedding-004' for gemini)",
    )

    @property
    def gemini_fallback_models(self) -> List[str]:
        """Returns clean list of fallback models split by comma."""
        if not self.gemini_fallback_models_raw:
            return []
        return [m.strip() for m in self.gemini_fallback_models_raw.split(",") if m.strip()]

    @field_validator("gemini_api_key", mode="before")
    @classmethod
    def clean_gemini_api_key(cls, v: str | None) -> str:
        """Strips leading/trailing whitespace and surrounding quotes."""
        if not v:
            return ""
        val = str(v).strip()
        # Strip matching surrounding quotes if user wrapped their key in quotes
        if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
            val = val[1:-1].strip()
        return val

    @field_validator("max_upload_size_mb")
    @classmethod
    def validate_max_upload_size(cls, v: int) -> int:
        if v <= 0 or v > 100:
            raise ValueError("MAX_UPLOAD_SIZE_MB must be between 1 and 100 MB.")
        return v

    def resolve_tesseract_path(self) -> str | None:
        """Finds the tesseract executable path on the system."""
        # 1. Explicit path in env
        if self.tesseract_cmd and os.path.isfile(self.tesseract_cmd):
            return self.tesseract_cmd

        # 2. In system PATH
        path_binary = shutil.which("tesseract")
        if path_binary:
            return path_binary

        # 3. Common Windows install locations
        win_candidates = [
            r"C:\Program Files\Tesseract-OCR\tesseract.exe",
            r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
            os.path.expandvars(r"%LOCALAPPDATA%\Tesseract-OCR\tesseract.exe"),
        ]
        for cand in win_candidates:
            if os.path.isfile(cand):
                return cand

        return None

    def validate_startup(self, require_llm: bool = True) -> None:
        """Validates critical startup configurations.

        Args:
            require_llm: Whether to strictly enforce GEMINI_API_KEY presence
                         (set to False during unit tests that do not invoke Gemini).
        """
        # Ensure directories exist
        self.upload_directory.mkdir(parents=True, exist_ok=True)
        self.chroma_persist_directory.mkdir(parents=True, exist_ok=True)

        if require_llm:
            clean_key = self.gemini_api_key.strip()
            if not clean_key or clean_key == "your_gemini_api_key_here":
                raise ConfigurationError(
                    "Missing or placeholder GEMINI_API_KEY. "
                    "Please create a .env file based on .env.example and set a valid GEMINI_API_KEY. "
                    "You can generate a free key at: https://aistudio.google.com/"
                )


@lru_cache
def get_settings() -> Settings:
    """Returns singleton instance of validated settings."""
    # Ensure environment variables are reloaded from .env if it was modified
    load_dotenv(dotenv_path=ENV_FILE_PATH, override=True)
    settings = Settings()
    return settings
