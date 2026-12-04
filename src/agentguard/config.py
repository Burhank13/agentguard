"""Application settings, loaded from environment variables and `.env`."""

from functools import lru_cache

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql+psycopg://agentguard:agentguard-dev@localhost:5432/agentguard"
    agentguard_env: str = "dev"
    log_level: str = "INFO"
    # Bearer token for operator-only API calls. None or blank disables operator access.
    operator_token: SecretStr | None = None


@lru_cache
def get_settings() -> Settings:
    return Settings()
