"""Custom exceptions for the Voiceify SDK."""

from __future__ import annotations

import re

_GEMINI_KEY_PATTERN = re.compile(r"AIza[0-9A-Za-z\-_]{20,}")


def redact_secrets(message: str, secrets: tuple[str | None, ...] = ()) -> str:
    """Remove API keys or known secret strings from error messages."""
    sanitized = _GEMINI_KEY_PATTERN.sub("[REDACTED_API_KEY]", message)
    for secret in secrets:
        if secret and len(secret) >= 6:
            sanitized = sanitized.replace(secret, "[REDACTED]")
    return sanitized


class VoiceifyError(Exception):
    """Base exception for all errors raised by Voiceify."""

    def __init__(self, message: str, *, secrets: tuple[str | None, ...] = ()) -> None:
        super().__init__(redact_secrets(message, secrets=secrets))


class InvalidAudioError(VoiceifyError):
    """Raised when an audio file path is missing, unreadable, empty, or invalid."""


class UnsupportedAudioFormatError(VoiceifyError):
    """Raised when the provided audio file format is not supported by Voiceify/Gemini."""


class ProviderError(VoiceifyError):
    """Raised when an underlying AI provider call fails (network, auth, quota, timeout)."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retryable: bool = False,
        secrets: tuple[str | None, ...] = (),
    ) -> None:
        self.status_code = status_code
        self.retryable = retryable
        super().__init__(message, secrets=secrets)


class TranscriptionError(VoiceifyError):
    """Raised when audio speech cannot be transcribed (e.g., silent or inaudible audio)."""


class ExtractionError(VoiceifyError):
    """Raised when structured prescription extraction fails or returns malformed output."""


class PrescriptionValidationError(VoiceifyError):
    """Raised when a structured prescription fails validation invariants."""
