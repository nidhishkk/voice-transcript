"""Public Voiceify SDK client."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

from voiceify.audio import validate_audio_file
from voiceify.config import DEFAULT_GEMINI_MODEL, VoiceifyConfig
from voiceify.exceptions import ExtractionError, ProviderError
from voiceify.extraction.extractor import PrescriptionExtractor
from voiceify.medicines.database import MedicineEntry
from voiceify.medicines.normalizer import MedicineNormalizer
from voiceify.providers.base import BaseProvider
from voiceify.providers.gemini import GeminiProvider
from voiceify.schemas.prescription import (
    Prescription,
    PrescriptionResult,
    ValidationResult,
    VerificationResult,
)
from voiceify.validation.validator import PrescriptionValidator
from voiceify.verification.medicine_verifier import MedicineVerifier


class Voiceify:
    """High-level SDK client for converting doctor audio or text into structured prescriptions."""

    def __init__(
        self,
        *,
        provider: str = "gemini",
        api_key: str | None = None,
        model: str = DEFAULT_GEMINI_MODEL,
        timeout_seconds: float = 60.0,
        max_retries: int = 2,
        config: VoiceifyConfig | None = None,
        normalizer: MedicineNormalizer | None = None,
        validator: PrescriptionValidator | None = None,
        provider_instance: BaseProvider | None = None,
    ) -> None:
        if config is not None:
            self.config = config
        else:
            self.config = VoiceifyConfig(
                provider=provider,
                api_key=api_key,
                model=model,
                timeout_seconds=timeout_seconds,
                max_retries=max_retries,
            )

        self._validator = validator or PrescriptionValidator()
        self._normalizer = normalizer or MedicineNormalizer()
        self._extractor = PrescriptionExtractor(
            normalizer=self._normalizer,
            validator=self._validator,
        )

        if provider_instance is not None:
            self._provider: BaseProvider = provider_instance
        else:
            self._provider = self._create_provider(self.config)

    def _create_provider(self, config: VoiceifyConfig) -> BaseProvider:
        if config.provider == "gemini":
            return GeminiProvider(config)
        raise ProviderError(
            f"Unsupported AI provider {config.provider!r}. Supported providers: 'gemini'.",
            secrets=(config.api_key,),
        )

    def process_audio(self, audio_path: str | Path) -> PrescriptionResult:
        """Transcribe a doctor's audio recording and extract a structured prescription.

        Args:
            audio_path: Path to a supported audio file (.wav, .mp3, .m4a, .flac, etc.).

        Returns:
            PrescriptionResult containing transcript, structured prescription,
            'pending_doctor_review' status, validation summary, and metadata.
        """
        validated_audio = validate_audio_file(audio_path)
        provider_response = self._provider.process_audio(validated_audio)
        return self._extractor.build_result(
            provider_response,
            input_type="audio",
            audio=validated_audio,
        )

    def extract_prescription(self, text: str) -> PrescriptionResult:
        """Extract a structured prescription directly from doctor dictation text.

        Args:
            text: Doctor's spoken or typed prescription instructions.

        Returns:
            PrescriptionResult containing the input transcript, structured prescription,
            'pending_doctor_review' status, validation summary, and metadata.

        Raises:
            ExtractionError: If the input text is empty or whitespace-only.
        """
        if not isinstance(text, str) or not text.strip():
            raise ExtractionError("Input dictation text cannot be empty.")

        provider_response = self._provider.extract_from_text(text.strip())
        return self._extractor.build_result(
            provider_response,
            input_type="text",
            audio=None,
        )

    def validate_prescription(
        self,
        prescription: Prescription | PrescriptionResult | dict[str, Any],
        *,
        strict: bool = False,
    ) -> ValidationResult:
        """Validate a structured prescription against schema and draft-invariant rules.

        NOTE: Performs structural validation only — does NOT perform clinical verification.

        Args:
            prescription: A Prescription, PrescriptionResult, or serialized dict.
            strict: If True, raise PrescriptionValidationError when errors exist.

        Returns:
            ValidationResult detailing errors, warnings, missing fields, and uncertainties.
        """
        return self._validator.validate(prescription, strict=strict)

    def verify_prescription(
        self,
        prescription: Prescription | PrescriptionResult,
        *,
        reference_entries: Iterable[MedicineEntry] | None = None,
        verifier: MedicineVerifier | None = None,
    ) -> PrescriptionResult | VerificationResult:
        """Verify extracted medicines against supplied reference data via Gemini.

        When given a PrescriptionResult, returns a deep copy with `.verification`
        populated (and verification warnings/uncertainties surfaced in `.validation`),
        without modifying any extracted Medicine fields. When given a Prescription,
        returns VerificationResult directly.
        """
        active_verifier = verifier or MedicineVerifier(self.config)
        if isinstance(prescription, PrescriptionResult):
            return active_verifier.verify_result(
                prescription,
                reference_entries=reference_entries,
            )
        return active_verifier.verify(
            prescription,
            reference_entries=reference_entries,
        )

    def __repr__(self) -> str:
        return (
            f"Voiceify(provider={self.config.provider!r}, "
            f"model={self.config.model!r})"
        )
