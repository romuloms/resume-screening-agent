from functools import lru_cache
from typing import Literal

from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration, read from environment variables or a local .env file."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    llm_provider: Literal["openai", "bedrock"] = "openai"
    llm_model: str = "gpt-4.1-mini"
    aws_region: str = "us-east-1"
    max_tool_rounds: int = 6
    # Local cache of results (one JSON per screening). The folder is ignored by git.
    cache_enabled: bool = True
    cache_dir: str = "cache"


@lru_cache
def get_settings() -> Settings:
    # Settings only reads its own fields from .env. Provider SDKs read their credentials
    # (OPENAI_API_KEY, AWS_PROFILE...) from the process environment, so export .env there too.
    # Variables already set in the environment win over the file.
    load_dotenv()
    return Settings()
