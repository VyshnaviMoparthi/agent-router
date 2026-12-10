"""Application settings, loaded from environment variables."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator

DEFAULT_DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "sample_data.json"


class Settings(BaseModel):
    app_name: str = "agent-router"
    environment: Literal["dev", "test", "staging", "prod"] = "dev"
    log_level: str = "INFO"

    # LLM
    llm_provider: Literal["fake", "openai"] = "fake"
    openai_api_key: str | None = None
    openai_model: str = "gpt-4o-mini"
    openai_base_url: str = "https://api.openai.com/v1"
    llm_timeout_s: float = Field(default=20.0, gt=0)
    llm_max_retries: int = Field(default=2, ge=0, le=5)

    # Routing
    router_min_confidence: float = Field(default=0.5, ge=0, le=1)

    # Tools
    tool_timeout_s: float = Field(default=5.0, gt=0)
    data_path: Path = DEFAULT_DATA_PATH

    # API
    api_keys: list[str] = Field(default_factory=list)
    rate_limit_per_minute: int = Field(default=60, ge=1)
    max_message_chars: int = Field(default=4000, ge=1)

    # Sessions
    session_ttl_s: int = Field(default=1800, ge=1)
    max_history_turns: int = Field(default=10, ge=0)

    @field_validator("api_keys", mode="before")
    @classmethod
    def _split_keys(cls, value: object) -> object:
        if isinstance(value, str):
            return [k.strip() for k in value.split(",") if k.strip()]
        return value

    @classmethod
    def from_env(cls, environ: dict[str, str] | None = None) -> Settings:
        env = dict(os.environ if environ is None else environ)
        values: dict[str, object] = {}
        for name in cls.model_fields:
            key = f"AGENT_ROUTER_{name.upper()}"
            if key in env:
                values[name] = env[key]
        # Common convention for the OpenAI key.
        if "openai_api_key" not in values and env.get("OPENAI_API_KEY"):
            values["openai_api_key"] = env["OPENAI_API_KEY"]
        return cls.model_validate(values)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings.from_env()
