"""Voiceify — Gemini-powered Voice-to-Prescription Python SDK."""

from voiceify.client import Voiceify
from voiceify.config import DEFAULT_GEMINI_MODEL, VoiceifyConfig
from voiceify.exceptions import (
    ExtractionError,
    InvalidAudioError,
    PrescriptionValidationError,
    ProviderError,
    TranscriptionError,
    UnsupportedAudioFormatError,
    VoiceifyError,
)
from voiceify.medicines.normalizer import MedicineNormalizer
from voiceify.schemas.prescription import (
    CorrectionRecord,
    Medicine,
    MedicineVerification,
    Prescription,
    PrescriptionResult,
    ProcessingMetadata,
    Transcript,
    Uncertainty,
    ValidationResult,
    VerificationResult,
    VerificationStatus,
)
from voiceify.validation.validator import PrescriptionValidator
from voiceify.verification.medicine_verifier import MedicineVerifier

__version__ = "0.1.0"

__all__ = [
    "CorrectionRecord",
    "DEFAULT_GEMINI_MODEL",
    "ExtractionError",
    "InvalidAudioError",
    "Medicine",
    "MedicineNormalizer",
    "MedicineVerification",
    "MedicineVerifier",
    "Prescription",
    "PrescriptionResult",
    "PrescriptionValidationError",
    "PrescriptionValidator",
    "ProcessingMetadata",
    "ProviderError",
    "Transcript",
    "TranscriptionError",
    "Uncertainty",
    "UnsupportedAudioFormatError",
    "ValidationResult",
    "VerificationResult",
    "VerificationStatus",
    "Voiceify",
    "VoiceifyConfig",
    "VoiceifyError",
    "__version__",
]
