"""Abstract provider interface for Voiceify."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from voiceify.audio import ValidatedAudioFile
from voiceify.extraction.prompts import GeminiExtractionPayload


@dataclass(frozen=True)
class ProviderExtractionResponse:
    """Raw structured response returned by an AI provider."""

    payload: GeminiExtractionPayload
    provider: str
    model: str
    upload_method: str
    request_count: int
    latency_ms: float


class BaseProvider(ABC):
    """Abstract base class for Voiceify AI providers."""

    name: str

    @abstractmethod
    def process_audio(self, audio: ValidatedAudioFile) -> ProviderExtractionResponse:
        """Transcribe audio and extract prescription data in one integrated operation."""

    @abstractmethod
    def extract_from_text(self, text: str) -> ProviderExtractionResponse:
        """Extract structured prescription data from doctor dictation text."""
