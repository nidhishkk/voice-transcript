"""Tests for Pydantic prescription schemas and API key redaction."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from voiceify.config import VoiceifyConfig
from voiceify.exceptions import ProviderError, redact_secrets
from voiceify.schemas import (
    CorrectionRecord,
    Medicine,
    Prescription,
    PrescriptionResult,
    ProcessingMetadata,
    Transcript,
    Uncertainty,
    ValidationResult,
)


def test_prescription_result_exposes_expected_attributes() -> None:
    med = Medicine(
        generic_name="Paracetamol",
        brand_name=None,
        recognized_name="Paracetamol",
        strength="500 mg",
        dosage="1 tablet",
        frequency="twice daily",
        timing="after food",
        duration="5 days",
        route=None,
        quantity=10,
        quantity_status="derived",
        additional_instructions=None,
        missing_fields=["route"],
        uncertainties=[],
    )
    prescription = Prescription(medicines=[med], status="pending_doctor_review")
    transcript = Transcript(text="Prescribe Paracetamol 500 mg...", language="en")
    metadata = ProcessingMetadata(
        provider="gemini",
        model="gemini-3.8-flash",
        input_type="audio",
        audio_format=".wav",
        audio_mime_type="audio/wav",
        audio_bytes=1024,
        upload_method="inline",
    )
    validation = ValidationResult(is_valid=True, warnings=["route missing"])

    result = PrescriptionResult(
        transcript=transcript,
        prescription=prescription,
        status="pending_doctor_review",
        processing_metadata=metadata,
        validation=validation,
    )

    assert str(result.transcript) == "Prescribe Paracetamol 500 mg..."
    assert result.prescription.medicines[0].generic_name == "Paracetamol"
    assert result.prescription.medicines[0].quantity == 10
    assert result.prescription.medicines[0].quantity_status == "derived"
    assert result.status == "pending_doctor_review"
    assert result.processing_metadata.provider == "gemini"
    assert "api_key" not in result.processing_metadata.model_dump()


def test_medicine_nullable_fields_and_uncertainty_models() -> None:
    med = Medicine(
        recognized_name="unclear drug",
        missing_fields=["generic_name", "strength", "dosage", "frequency", "duration", "route"],
        uncertainties=[
            Uncertainty(
                field="generic_name",
                reason="Audio was muffled.",
                original_text="muffled name",
                candidates=["Cefixime", "Cefuroxime"],
            )
        ],
        corrections=[
            CorrectionRecord(
                field="dosage",
                previous_value="2 tablets",
                corrected_value="1 tablet",
            )
        ],
    )
    assert med.generic_name is None
    assert med.quantity is None
    assert med.quantity_status == "unknown"
    assert len(med.uncertainties) == 1
    assert med.uncertainties[0].candidates == ["Cefixime", "Cefuroxime"]
    assert med.corrections[0].previous_value == "2 tablets"


def test_status_must_be_pending_doctor_review() -> None:
    with pytest.raises(ValidationError):
        Prescription(medicines=[], status="approved")  # type: ignore[arg-type]


def test_config_and_exceptions_never_expose_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    secret = "AIzaSyDummySecretKeyValue1234567890"
    monkeypatch.setenv("GEMINI_API_KEY", secret)
    cfg = VoiceifyConfig(load_env=False)

    assert secret not in repr(cfg)
    assert secret not in str(cfg)

    err = ProviderError(f"Auth failed with key {secret}", secrets=(secret,))
    assert secret not in str(err)
    assert "[REDACTED" in str(err)
    assert secret not in redact_secrets(f"raw={secret}", secrets=(secret,))
