"""Application settings, loaded from environment variables and `.env`."""

import datetime as dt
from functools import lru_cache
from pathlib import Path
from typing import Literal, Self

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from agentguard.monitor.rules import Thresholds


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Owner login: runs migrations and creates the app login. The app never uses it
    # unless APP_DATABASE_URL is unset.
    database_url: str = "postgresql+psycopg://agentguard:agentguard-dev@localhost:5432/agentguard"
    # Restricted login the gateway and CLI connect as (see `agentguard db create-app-user`).
    app_database_url: str | None = None
    agentguard_env: str = "dev"
    log_level: str = "INFO"
    # Bearer token for operator-only API calls. None or blank disables operator access.
    operator_token: SecretStr | None = None
    # How long a request above the approval threshold waits for a human. After that the
    # gateway rejects it (reason EXPIRED) and it stops reserving part of the cap.
    approval_ttl_seconds: int = Field(default=900, gt=0, le=7 * 24 * 3600)

    # Monitor rules (see agentguard.monitor.rules). Windows are in seconds.
    monitor_velocity_max_requests: int = Field(default=20, gt=0)
    monitor_velocity_window_seconds: int = Field(default=300, gt=0)
    monitor_spike_percent_of_cap: int = Field(default=50, gt=0, le=100)
    monitor_spike_window_seconds: int = Field(default=600, gt=0)
    monitor_denials_min: int = Field(default=5, gt=0)
    monitor_denials_window_seconds: int = Field(default=600, gt=0)

    # The demo agent (agentguard.agent). Blank key: the Anthropic SDK looks for
    # credentials itself (ANTHROPIC_API_KEY in the environment, or an `ant auth login`).
    anthropic_api_key: SecretStr | None = None
    agent_model: str = Field(default="claude-sonnet-5-5", min_length=1)

    # Anchoring (agentguard.anchoring): where Merkle roots of the audit log are published.
    # "local": a JSONL file at ANCHOR_FILE (dev and tests, or write-once storage).
    # "rfc3161": tokens from the Time-Stamp Authority at ANCHOR_TSA_URL, checked against
    #   the CA certificates in ANCHOR_TSA_CERTS; copies kept in ANCHOR_TOKEN_FILE.
    # "none": no witness; `audit verify` then cannot catch a fully rebuilt log.
    anchor_type: Literal["local", "rfc3161", "none"] = "local"
    anchor_file: Path = Path("anchors.jsonl")
    anchor_tsa_url: str = ""
    anchor_tsa_certs: Path | None = None
    anchor_token_file: Path = Path("anchor_tokens.jsonl")
    # `agentguard anchor run` repeats every this many seconds (unset: runs once). Entries
    # are only protected against a full rewrite once anchored, so this is the window.
    anchor_every_seconds: int | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def _tsa_configured(self) -> Self:
        if self.anchor_type == "rfc3161" and not (self.anchor_tsa_url and self.anchor_tsa_certs):
            raise ValueError("ANCHOR_TYPE=rfc3161 needs ANCHOR_TSA_URL and ANCHOR_TSA_CERTS")
        return self

    @property
    def approval_ttl(self) -> dt.timedelta:
        return dt.timedelta(seconds=self.approval_ttl_seconds)

    @property
    def monitor_thresholds(self) -> Thresholds:
        return Thresholds(
            velocity_max_requests=self.monitor_velocity_max_requests,
            velocity_window=dt.timedelta(seconds=self.monitor_velocity_window_seconds),
            spike_percent_of_cap=self.monitor_spike_percent_of_cap,
            spike_window=dt.timedelta(seconds=self.monitor_spike_window_seconds),
            denials_min=self.monitor_denials_min,
            denials_window=dt.timedelta(seconds=self.monitor_denials_window_seconds),
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()
