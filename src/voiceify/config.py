"""Configuration management for the Voiceify SDK."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
DEFAULT_TIMEOUT_SECONDS = 60.0
DEFAULT_MAX_RETRIES = 2
DEFAULT_RETRY_BACKOFF_SECONDS = 1.0
DEFAULT_INLINE_AUDIO_MAX_BYTES = 20 * 1024 * 1024  # 20 MB threshold before Files API upload


@dataclass
class VoiceifyConfig:
    """Configuration for Voiceify client and providers.

    API keys are excluded from string representations and logs.
    """

    provider: str = "gemini"
    api_key: str | None = field(default=None, repr=False)
    model: str = DEFAULT_GEMINI_MODEL
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    max_retries: int = DEFAULT_MAX_RETRIES
    retry_backoff_seconds: float = DEFAULT_RETRY_BACKOFF_SECONDS
    inline_audio_max_bytes: int = DEFAULT_INLINE_AUDIO_MAX_BYTES
    temperature: float = 0.0
    load_env: bool = True

    def __post_init__(self) -> None:
        if self.load_env:
            load_dotenv(override=False)

        self.provider = self.provider.strip().lower()

        if not self.api_key:
            env_key = os.getenv("GEMINI_API_KEY", "").strip()
            self.api_key = env_key or None

        env_model = os.getenv("GEMINI_MODEL", "").strip()
        if self.model == DEFAULT_GEMINI_MODEL and env_model:
            self.model = env_model

        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive.")
        if self.max_retries < 0:
            raise ValueError("max_retries must be non-negative.")
        if self.retry_backoff_seconds < 0:
            raise ValueError("retry_backoff_seconds must be non-negative.")
        if self.inline_audio_max_bytes <= 0:
            raise ValueError("inline_audio_max_bytes must be positive.")

    def __str__(self) -> str:
        masked = "***" if self.api_key else "unset"
        return (
            f"VoiceifyConfig(provider={self.provider!r}, model={self.model!r}, "
            f"api_key={masked}, timeout_seconds={self.timeout_seconds})"
        )
