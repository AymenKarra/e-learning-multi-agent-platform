from pydantic_settings import BaseSettings
from pydantic import Field
from typing import Optional
import os


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # OpenAI
    openai_api_key: str = Field(..., env="OPENAI_API_KEY")

    # Model settings
    llm_model: str = Field(default="gpt-4o-mini", env="LLM_MODEL")
    embedding_model: str = Field(default="text-embedding-3-small", env="EMBEDDING_MODEL")

    # Paths
    chroma_persist_dir: str = Field(default="./data/chroma", env="CHROMA_PERSIST_DIR")
    data_dir: str = Field(default="./data", env="DATA_DIR")

    # Logging
    log_level: str = Field(default="INFO", env="LOG_LEVEL")

    # Agent settings
    max_iterations: int = Field(default=10, env="MAX_ITERATIONS")
    temperature: float = Field(default=0.7, env="TEMPERATURE")

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


def get_settings() -> Settings:
    """Get application settings singleton."""
    return Settings()
