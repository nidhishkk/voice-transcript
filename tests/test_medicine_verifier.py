"""Unit tests for the Gemini-powered medicine verification service."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from google.genai import errors as genai_errors

from voiceify import (
    ExtractionError,
    Medicine,
    MedicineVerifier,
    Prescription,
    PrescriptionResult,
    ProcessingMetadata,
    ProviderError,
    Transcript,
    Uncertainty,
    ValidationResult,
    Voiceify,
    VoiceifyConfig,
)
from voiceify.medicines.database import MedicineEntry
from voiceify.verification.medicine_verifier import (
    VERIFICATION_SYSTEM_INSTRUCTION,
    GeminiVerificationPayload,
    _GeminiMedicineVerificationItem,
    _GeminiVerificationUncertainty,
)


def _mock_client(response: object) -> MagicMock:
    client = MagicMock()
    client.models.generate_content.return_value = response
    return client


def _make_config(
    *,
    api_key: str = "AIzaDummyVerifyKey1234567890",
    max_retries: int = 2,
) -> VoiceifyConfig:
    return VoiceifyConfig(
        api_key=api_key,
        max_retries=max_retries,
        retry_backoff_seconds=0.0,
        load_env=False,
    )


def _make_result(medicines: list[Medicine]) -> PrescriptionResult:
    prescription = Prescription(medicines=medicines, status="pending_doctor_review")
    return PrescriptionResult(
        transcript=Transcript(text="Doctor dictation", source="text"),
        prescription=prescription,
        status="pending_doctor_review",
        processing_metadata=ProcessingMetadata(
            provider="gemini",
            model="gemini-3.8-flash",
            input_type="text",
        ),
        validation=ValidationResult(is_valid=True, warnings=[]),
    )


def test_cetirizine_100mg_is_flagged_as_needs_verification_and_preserved() -> None:
    med = Medicine(
        generic_name="Cetirizine",
        recognized_name="Cetirizine",
        strength="100 mg",
        dosage="1 tablet",
        frequency="once daily",
        duration="5 days",
    )
    payload = GeminiVerificationPayload(
        items=[
            _GeminiMedicineVerificationItem(
                medicine_index=0,
                status="verified_against_reference",
                name_consistent=True,
                strength_matches_reference=True,
                dosage_frequency_consistent=True,
            )
        ]
    )
    mock_client = _mock_client(SimpleNamespace(parsed=payload, text="{}"))
    verifier = MedicineVerifier(_make_config(), client=mock_client)

    result = verifier.verify_result(_make_result([med]))

    assert result.status == "pending_doctor_review"
    assert result.prescription.status == "pending_doctor_review"
    preserved = result.prescription.medicines[0]
    assert preserved.generic_name == "Cetirizine"
    assert preserved.strength == "100 mg"
    assert preserved.dosage == "1 tablet"
    assert preserved.frequency == "once daily"

    assert result.verification is not None
    assert result.verification.overall_status == "needs_verification"
    mv = result.verification.medicine_verifications[0]
    assert mv.status == "needs_verification"
    assert mv.strength_matches_reference is False
    assert mv.reference_strengths == ["5 mg", "10 mg"]
    assert any("100 mg" in w for w in mv.warnings)
    assert any(u.field == "strength" for u in mv.uncertainties)
    assert result.validation is not None
    assert any("100 mg" in w for w in result.validation.warnings)
    assert result.validation.uncertainties_count >= 1

    call_kwargs = mock_client.models.generate_content.call_args.kwargs
    assert VERIFICATION_SYSTEM_INSTRUCTION in call_kwargs["config"].system_instruction


def test_matching_reference_strength_returns_verified_against_reference() -> None:
    med = Medicine(
        generic_name="Paracetamol",
        recognized_name="Paracetamol",
        strength="500 mg",
        dosage="1 tablet",
        frequency="twice daily",
        duration="5 days",
    )
    payload = GeminiVerificationPayload(
        items=[
            _GeminiMedicineVerificationItem(
                medicine_index=0,
                status="verified_against_reference",
                name_consistent=True,
                strength_matches_reference=True,
                dosage_frequency_consistent=True,
                notes="Strength matches supplied reference data.",
            )
        ]
    )
    mock_client = _mock_client(SimpleNamespace(parsed=payload, text="{}"))
    verifier = MedicineVerifier(_make_config(), client=mock_client)

    ver = verifier.verify(Prescription(medicines=[med]))

    assert ver.overall_status == "verified_against_reference"
    assert ver.requires_doctor_review is True
    mv = ver.medicine_verifications[0]
    assert mv.status == "verified_against_reference"
    assert mv.name_consistent is True
    assert mv.strength_matches_reference is True
    assert mv.dosage_frequency_consistent is True
    assert "500 mg" in mv.reference_strengths


def test_medicine_absent_from_reference_database_is_not_found() -> None:
    med = Medicine(
        generic_name="Zolpidem",
        recognized_name="Zolpidem",
        strength="10 mg",
        dosage="1 tablet",
        frequency="once daily",
    )
    payload = GeminiVerificationPayload(
        items=[
            _GeminiMedicineVerificationItem(
                medicine_index=0,
                status="verified_against_reference",
                name_consistent=True,
                strength_matches_reference=True,
                dosage_frequency_consistent=True,
            )
        ]
    )
    mock_client = _mock_client(SimpleNamespace(parsed=payload, text="{}"))
    verifier = MedicineVerifier(_make_config(), client=mock_client)

    ver = verifier.verify(Prescription(medicines=[med]))

    assert ver.overall_status == "not_found_in_reference"
    mv = ver.medicine_verifications[0]
    assert mv.status == "not_found_in_reference"
    assert mv.strength_matches_reference is None
    assert mv.reference_strengths == []
    assert any("not found" in w.lower() for w in mv.warnings)


def test_reference_without_strengths_cannot_verify_strength() -> None:
    custom_ref = (MedicineEntry(generic_name="CustomDrug", common_strengths=()),)
    med = Medicine(
        generic_name="CustomDrug",
        recognized_name="CustomDrug",
        strength="25 mg",
    )
    payload = GeminiVerificationPayload(
        items=[
            _GeminiMedicineVerificationItem(
                medicine_index=0,
                status="verified_against_reference",
                name_consistent=True,
                strength_matches_reference=True,
            )
        ]
    )
    mock_client = _mock_client(SimpleNamespace(parsed=payload, text="{}"))
    verifier = MedicineVerifier(_make_config(), client=mock_client)

    ver = verifier.verify(Prescription(medicines=[med]), reference_entries=custom_ref)

    mv = ver.medicine_verifications[0]
    assert mv.status == "needs_verification"
    assert mv.strength_matches_reference is None
    assert mv.reference_strengths == []


def test_unknown_or_ambiguous_strength_never_returns_verified() -> None:
    med = Medicine(
        generic_name="Amoxicillin",
        recognized_name="Amoxicillin",
        strength=None,
        dosage="1 capsule",
        frequency="twice daily",
        uncertainties=[
            Uncertainty(
                field="strength",
                reason="Strength was mumbled in the recording.",
                original_text="[unclear mg]",
            )
        ],
    )
    payload = GeminiVerificationPayload(
        items=[
            _GeminiMedicineVerificationItem(
                medicine_index=0,
                status="verified_against_reference",
                name_consistent=True,
                strength_matches_reference=None,
                uncertainties=[
                    _GeminiVerificationUncertainty(
                        field="strength",
                        reason="Missing strength in extracted prescription.",
                    )
                ],
            )
        ]
    )
    mock_client = _mock_client(SimpleNamespace(parsed=payload, text="{}"))
    verifier = MedicineVerifier(_make_config(), client=mock_client)

    ver = verifier.verify(Prescription(medicines=[med]))

    assert ver.overall_status == "ambiguous"
    mv = ver.medicine_verifications[0]
    assert mv.status == "ambiguous"
    assert mv.strength_matches_reference is None


def test_malformed_gemini_json_raises_extraction_error_without_retries() -> None:
    med = Medicine(generic_name="Paracetamol", recognized_name="Paracetamol", strength="500 mg")
    mock_client = _mock_client(SimpleNamespace(parsed=None, text="{invalid json"))
    verifier = MedicineVerifier(_make_config(max_retries=2), client=mock_client)

    with pytest.raises(ExtractionError):
        verifier.verify(Prescription(medicines=[med]))

    assert mock_client.models.generate_content.call_count == 1


def test_timeout_retries_boundedly_then_raises_provider_error() -> None:
    med = Medicine(generic_name="Paracetamol", recognized_name="Paracetamol", strength="500 mg")
    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = TimeoutError("Request timed out")
    verifier = MedicineVerifier(_make_config(max_retries=2), client=mock_client)

    with pytest.raises(ProviderError) as exc_info:
        verifier.verify(Prescription(medicines=[med]))

    assert exc_info.value.retryable is True
    assert "timed out" in str(exc_info.value).lower()
    assert mock_client.models.generate_content.call_count == 3


def test_authentication_failure_does_not_retry_and_redacts_key() -> None:
    secret = "AIzaDummyVerifyAuthSecret9876543210"
    med = Medicine(generic_name="Paracetamol", recognized_name="Paracetamol", strength="500 mg")
    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = genai_errors.ClientError(
        401,
        {
            "error": {
                "code": 401,
                "status": "UNAUTHENTICATED",
                "message": f"Invalid API key: {secret}",
            }
        },
        None,
    )
    verifier = MedicineVerifier(_make_config(api_key=secret, max_retries=2), client=mock_client)

    with pytest.raises(ProviderError) as exc_info:
        verifier.verify(Prescription(medicines=[med]))

    assert exc_info.value.status_code == 401
    assert exc_info.value.retryable is False
    assert secret not in str(exc_info.value)
    assert mock_client.models.generate_content.call_count == 1


def test_multiple_medicines_with_different_verification_results() -> None:
    meds = [
        Medicine(
            generic_name="Paracetamol",
            recognized_name="Paracetamol",
            strength="500 mg",
            dosage="1 tablet",
            frequency="twice daily",
        ),
        Medicine(
            generic_name="Cetirizine",
            recognized_name="Cetirizine",
            strength="100 mg",
            dosage="1 tablet",
            frequency="once daily",
        ),
        Medicine(
            generic_name="Zolpidem",
            recognized_name="Zolpidem",
            strength="10 mg",
            dosage="1 tablet",
            frequency="once daily",
        ),
    ]
    payload = GeminiVerificationPayload(
        items=[
            _GeminiMedicineVerificationItem(
                medicine_index=0,
                status="verified_against_reference",
                name_consistent=True,
                strength_matches_reference=True,
                dosage_frequency_consistent=True,
            ),
            _GeminiMedicineVerificationItem(
                medicine_index=1,
                status="needs_verification",
                name_consistent=True,
                strength_matches_reference=False,
                dosage_frequency_consistent=True,
                warnings=["Cetirizine 100 mg does not match reference strengths ['5 mg', '10 mg']."],
            ),
            _GeminiMedicineVerificationItem(
                medicine_index=2,
                status="not_found_in_reference",
                name_consistent=None,
                strength_matches_reference=None,
                dosage_frequency_consistent=True,
                warnings=["Zolpidem not found in supplied reference data."],
            ),
        ]
    )
    mock_client = _mock_client(SimpleNamespace(parsed=payload, text="{}"))
    cfg = _make_config()
    verifier = MedicineVerifier(cfg, client=mock_client)
    sdk = Voiceify(config=cfg, provider_instance=MagicMock())

    enriched = sdk.verify_prescription(_make_result(meds), verifier=verifier)

    assert isinstance(enriched, PrescriptionResult)
    assert enriched.status == "pending_doctor_review"
    assert enriched.verification is not None
    assert enriched.verification.overall_status == "needs_verification"
    statuses = [mv.status for mv in enriched.verification.medicine_verifications]
    assert statuses == [
        "verified_against_reference",
        "needs_verification",
        "not_found_in_reference",
    ]
    assert [m.strength for m in enriched.prescription.medicines] == [
        "500 mg",
        "100 mg",
        "10 mg",
    ]
