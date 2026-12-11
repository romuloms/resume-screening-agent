from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration, read from environment variables or a local .env file."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    llm_provider: Literal["openai", "bedrock"] = "openai"
    llm_model: str = "gpt-4.1-mini"
    aws_region: str = "us-east-1"
    max_tool_rounds: int = 6


@lru_cache
def get_settings() -> Settings:
    return Settings()
