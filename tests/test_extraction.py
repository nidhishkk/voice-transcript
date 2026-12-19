"""Tests for quantity derivation, GeminiProvider parsing, retries, and extraction scenarios."""

from __future__ import annotations

import io
import math
import struct
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from google.genai import errors as genai_errors

from voiceify.audio import validate_audio_file
from voiceify.config import VoiceifyConfig
from voiceify.exceptions import ExtractionError, ProviderError, TranscriptionError
from voiceify.extraction import (
    REQUIRED_SYSTEM_INSTRUCTION,
    GeminiCorrection,
    GeminiExtractedMedicine,
    GeminiExtractionPayload,
    GeminiUncertainty,
    PrescriptionExtractor,
    derive_unambiguous_quantity,
    normalize_dosage,
)
from voiceify.providers.gemini import GeminiProvider


def _make_wav(path: Path) -> Path:
    """Create a synthetic speech-like modulated WAV fixture."""
    sample_rate = 16000
    duration_seconds = 1.0
    num_samples = int(sample_rate * duration_seconds)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        for i in range(num_samples):
            t = i / sample_rate
            env = max(0.0, math.sin(2 * math.pi * 3.0 * t)) if (0.1 < (t % 0.8) < 0.7) else 0.02
            val = int(env * (5000 * math.sin(2 * math.pi * 440 * t) + 2500 * math.sin(2 * math.pi * 1100 * t)))
            frames.extend(struct.pack("<h", max(-32767, min(32767, val))))
        wf.writeframes(bytes(frames))
    path.write_bytes(buf.getvalue())
    return path


def _make_silence_wav(path: Path) -> Path:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * 8000)
    path.write_bytes(buf.getvalue())
    return path


def _make_noise_wav(path: Path) -> Path:
    sample_rate = 16000
    num_samples = int(sample_rate * 1.5)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        for i in range(num_samples):
            val = int(120 * math.sin(2 * math.pi * 110 * i / sample_rate) + ((i * 73) % 90 - 45))
            frames.extend(struct.pack("<h", val))
        wf.writeframes(bytes(frames))
    path.write_bytes(buf.getvalue())
    return path


def _mock_gemini_client(response: object) -> MagicMock:
    client = MagicMock()
    client.models.generate_content.return_value = response
    return client


def test_quantity_derivation_unambiguous_cases() -> None:
    assert derive_unambiguous_quantity("1 tablet", "twice daily", "5 days") == 10
    assert derive_unambiguous_quantity("one tablet", "once daily", "7 days") == 7
    assert derive_unambiguous_quantity("2 capsules", "three times daily", "1 week") == 42
    assert derive_unambiguous_quantity("1 puff", "every 12 hours", "3 days") == 6


def test_quantity_derivation_rejects_ambiguous_or_missing_fields() -> None:
    assert derive_unambiguous_quantity(None, "twice daily", "5 days") is None
    assert derive_unambiguous_quantity("1 tablet", None, "5 days") is None
    assert derive_unambiguous_quantity("1 tablet", "twice daily", None) is None
    assert derive_unambiguous_quantity("1 tablet", "as needed", "5 days") is None
    assert derive_unambiguous_quantity("1-2 tablets", "twice daily", "5 days") is None
    assert derive_unambiguous_quantity("5 ml", "twice daily", "5 days") is None
    assert derive_unambiguous_quantity("1 tablet", "once daily", "1 month") is None


def test_single_and_multiple_medicines_extraction_matches_expected_structure(
    tmp_path: Path,
) -> None:
    wav_path = _make_wav(tmp_path / "rx.wav")
    audio = validate_audio_file(wav_path)

    payload = GeminiExtractionPayload(
        transcript_text=(
            "Prescribe Paracetamol 500 milligrams, one tablet twice daily after food "
            "for five days. Also prescribe Vitamin C 500 milligrams, one tablet once "
            "daily for seven days."
        ),
        language="en",
        is_audible=True,
        medicines=[
            GeminiExtractedMedicine(
                generic_name="Paracetamol",
                recognized_name="Paracetamol",
                strength="500 mg",
                dosage="1 tablet",
                frequency="twice daily",
                timing="after food",
                duration="5 days",
                route=None,
                quantity=10,
                quantity_status="derived",
                missing_fields=["route"],
            ),
            GeminiExtractedMedicine(
                generic_name="Vitamin C",
                recognized_name="Vitamin C",
                strength="500 mg",
                dosage="1 tablet",
                frequency="once daily",
                timing=None,
                duration="7 days",
                route=None,
                quantity=7,
                quantity_status="derived",
                missing_fields=["route"],
            ),
        ],
    )

    mock_client = _mock_gemini_client(SimpleNamespace(parsed=payload, text="{}"))
    cfg = VoiceifyConfig(api_key="AIzaDummyTestKey1234567890", load_env=False)
    provider = GeminiProvider(cfg, client=mock_client)

    provider_resp = provider.process_audio(audio)
    result = PrescriptionExtractor().build_result(
        provider_resp, input_type="audio", audio=audio
    )

    # Verify a single integrated Gemini request was made with the required system instruction.
    assert mock_client.models.generate_content.call_count == 1
    call_kwargs = mock_client.models.generate_content.call_args.kwargs
    assert REQUIRED_SYSTEM_INSTRUCTION in call_kwargs["config"].system_instruction

    assert len(result.prescription.medicines) == 2
    med1, med2 = result.prescription.medicines
    assert med1.generic_name == "Paracetamol"
    assert med1.quantity == 10
    assert med1.quantity_status == "derived"
    assert med1.missing_fields == ["route"]

    assert med2.generic_name == "Vitamin C"
    assert med2.quantity == 7
    assert med2.quantity_status == "derived"
    assert med2.timing is None
    assert result.status == "pending_doctor_review"
    assert result.processing_metadata.request_count == 1


def test_missing_strength_frequency_duration_and_unclear_medicine(tmp_path: Path) -> None:
    wav_path = _make_wav(tmp_path / "missing_fields.wav")
    audio = validate_audio_file(wav_path)

    payload = GeminiExtractionPayload(
        transcript_text="Give [unclear: Cef...] after food.",
        language="en",
        is_audible=True,
        medicines=[
            GeminiExtractedMedicine(
                generic_name=None,
                recognized_name="Cef...",
                strength=None,
                dosage=None,
                frequency=None,
                timing="after food",
                duration=None,
                route=None,
                quantity=None,
                quantity_status="unknown",
                uncertainties=[
                    GeminiUncertainty(
                        field="generic_name",
                        reason="Medicine name was partially inaudible.",
                        original_text="Cef...",
                        candidates=["Cefixime", "Cefuroxime"],
                    )
                ],
            )
        ],
    )

    mock_client = _mock_gemini_client(SimpleNamespace(parsed=payload, text="{}"))
    cfg = VoiceifyConfig(api_key="AIzaDummyTestKey1234567890", load_env=False)
    provider = GeminiProvider(cfg, client=mock_client)

    result = PrescriptionExtractor().build_result(
        provider.process_audio(audio), input_type="audio", audio=audio
    )
    med = result.prescription.medicines[0]
    assert med.strength is None
    assert med.frequency is None
    assert med.duration is None
    assert med.quantity is None
    assert med.quantity_status == "unknown"
    assert set(med.missing_fields) == {
        "generic_name",
        "strength",
        "dosage",
        "frequency",
        "duration",
        "route",
    }
    assert len(med.uncertainties) == 1
    assert med.normalization_status == "fuzzy_uncertain"


def test_doctor_self_correction_is_traceable(tmp_path: Path) -> None:
    wav_path = _make_wav(tmp_path / "correction.wav")
    audio = validate_audio_file(wav_path)

    payload = GeminiExtractionPayload(
        transcript_text=(
            "Prescribe Amoxicillin 250 mg, sorry, make that 500 mg, "
            "one capsule twice daily for seven days."
        ),
        language="en",
        is_audible=True,
        has_self_corrections=True,
        correction_notes=["Doctor changed strength from 250 mg to 500 mg."],
        medicines=[
            GeminiExtractedMedicine(
                generic_name="Amoxicillin",
                recognized_name="Amoxicillin",
                strength="500 mg",
                dosage="1 capsule",
                frequency="twice daily",
                duration="7 days",
                corrections=[
                    GeminiCorrection(
                        field="strength",
                        previous_value="250 mg",
                        corrected_value="500 mg",
                        transcript_excerpt="Amoxicillin 250 mg, sorry, make that 500 mg",
                        notes="Doctor self-corrected during dictation.",
                    )
                ],
            )
        ],
    )

    mock_client = _mock_gemini_client(SimpleNamespace(parsed=payload, text="{}"))
    cfg = VoiceifyConfig(api_key="AIzaDummyTestKey1234567890", load_env=False)
    provider = GeminiProvider(cfg, client=mock_client)

    result = PrescriptionExtractor().build_result(
        provider.process_audio(audio), input_type="audio", audio=audio
    )
    assert result.transcript.has_self_corrections is True
    assert "250 mg" in result.transcript.text
    assert result.prescription.medicines[0].strength == "500 mg"
    assert result.prescription.medicines[0].quantity == 14
    assert result.prescription.corrections[0].previous_value == "250 mg"
    assert result.prescription.corrections[0].corrected_value == "500 mg"


def test_invalid_gemini_json_raises_extraction_error_without_retries(
    tmp_path: Path,
) -> None:
    wav_path = _make_wav(tmp_path / "bad_json.wav")
    audio = validate_audio_file(wav_path)

    mock_client = _mock_gemini_client(SimpleNamespace(parsed=None, text="{not valid json"))
    cfg = VoiceifyConfig(
        api_key="AIzaDummyTestKey1234567890",
        max_retries=2,
        retry_backoff_seconds=0.0,
        load_env=False,
    )
    provider = GeminiProvider(cfg, client=mock_client)

    with pytest.raises(ExtractionError):
        provider.process_audio(audio)

    # Must NOT retry invalid model JSON output indefinitely.
    assert mock_client.models.generate_content.call_count == 1


def test_inaudible_audio_raises_transcription_error(tmp_path: Path) -> None:
    wav_path = _make_wav(tmp_path / "silence.wav")
    audio = validate_audio_file(wav_path)

    payload = GeminiExtractionPayload(
        transcript_text="",
        is_audible=False,
        medicines=[],
    )
    mock_client = _mock_gemini_client(SimpleNamespace(parsed=payload, text="{}"))
    cfg = VoiceifyConfig(api_key="AIzaDummyTestKey1234567890", load_env=False)
    provider = GeminiProvider(cfg, client=mock_client)

    with pytest.raises(TranscriptionError):
        provider.process_audio(audio)


def test_gemini_api_transient_failure_retries_then_raises_provider_error(
    tmp_path: Path,
) -> None:
    wav_path = _make_wav(tmp_path / "retry.wav")
    audio = validate_audio_file(wav_path)

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = genai_errors.ServerError(
        503, {"error": {"message": "Service unavailable"}}, None
    )

    cfg = VoiceifyConfig(
        api_key="AIzaDummyTestKey1234567890",
        max_retries=2,
        retry_backoff_seconds=0.0,
        load_env=False,
    )
    provider = GeminiProvider(cfg, client=mock_client)

    with pytest.raises(ProviderError) as exc_info:
        provider.process_audio(audio)

    assert exc_info.value.status_code == 503
    assert exc_info.value.retryable is True
    assert mock_client.models.generate_content.call_count == 3


def test_gemini_api_429_transient_rate_limit_uses_bounded_retries(
    tmp_path: Path,
) -> None:
    wav_path = _make_wav(tmp_path / "rate_limit.wav")
    audio = validate_audio_file(wav_path)

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = genai_errors.ClientError(
        429,
        {
            "error": {
                "code": 429,
                "status": "RESOURCE_EXHAUSTED",
                "message": "Rate limit exceeded. Please try again shortly.",
            }
        },
        None,
    )

    cfg = VoiceifyConfig(
        api_key="AIzaDummyTestKey1234567890",
        max_retries=2,
        retry_backoff_seconds=0.0,
        load_env=False,
    )
    provider = GeminiProvider(cfg, client=mock_client)

    with pytest.raises(ProviderError) as exc_info:
        provider.process_audio(audio)

    assert exc_info.value.status_code == 429
    assert exc_info.value.retryable is True
    assert "rate limit" in str(exc_info.value).lower()
    assert mock_client.models.generate_content.call_count == 3


def test_gemini_api_429_permanent_quota_billing_fails_without_retrying(
    tmp_path: Path,
) -> None:
    wav_path = _make_wav(tmp_path / "quota_exhausted.wav")
    audio = validate_audio_file(wav_path)

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = genai_errors.ClientError(
        429,
        {
            "error": {
                "code": 429,
                "status": "RESOURCE_EXHAUSTED",
                "message": (
                    "You exceeded your current quota, please check your plan and billing "
                    "details. Quota exceeded for metric: GenerateRequestsPerDay, limit: 0."
                ),
            }
        },
        None,
    )

    cfg = VoiceifyConfig(
        api_key="AIzaDummyTestKey1234567890",
        max_retries=2,
        retry_backoff_seconds=0.0,
        load_env=False,
    )
    provider = GeminiProvider(cfg, client=mock_client)

    with pytest.raises(ProviderError) as exc_info:
        provider.process_audio(audio)

    assert exc_info.value.status_code == 429
    assert exc_info.value.retryable is False
    assert "quota or billing limit exhausted" in str(exc_info.value).lower()
    assert mock_client.models.generate_content.call_count == 1


def test_gemini_api_authentication_error_fails_without_retrying_or_leaking_key(
    tmp_path: Path,
) -> None:
    wav_path = _make_wav(tmp_path / "auth_fail.wav")
    audio = validate_audio_file(wav_path)
    secret = "AIzaDummySecretAuthTestKey987654321"

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = genai_errors.ClientError(
        401,
        {
            "error": {
                "code": 401,
                "status": "UNAUTHENTICATED",
                "message": f"API key not valid: {secret}",
            }
        },
        None,
    )

    cfg = VoiceifyConfig(
        api_key=secret,
        max_retries=2,
        retry_backoff_seconds=0.0,
        load_env=False,
    )
    provider = GeminiProvider(cfg, client=mock_client)

    with pytest.raises(ProviderError) as exc_info:
        provider.process_audio(audio)

    assert exc_info.value.status_code == 401
    assert exc_info.value.retryable is False
    assert secret not in str(exc_info.value)
    assert "authentication" in str(exc_info.value).lower()
    assert mock_client.models.generate_content.call_count == 1


@pytest.mark.parametrize(
    ("raw_dosage", "expected"),
    [
        ("one tablet", "1 tablet"),
        ("two capsules", "2 capsules"),
        ("three drops", "3 drops"),
        ("five ml", "5 ml"),
        ("ten milliliters", "10 milliliters"),
        ("a tablet", "1 tablet"),
        ("single puff", "1 puff"),
        ("one to two tablets", "1 to 2 tablets"),
        ("one or two puffs", "1 or 2 puffs"),
        ("one tablet at bedtime", "1 tablet at bedtime"),
        ("1 tablet", "1 tablet"),
        ("half a tablet", "half a tablet"),
        ("take as directed", "take as directed"),
        (None, None),
        ("   ", None),
    ],
)
def test_dosage_number_word_normalization(
    raw_dosage: str | None, expected: str | None
) -> None:
    assert normalize_dosage(raw_dosage) == expected


def test_extractor_normalizes_number_word_dosage_end_to_end(tmp_path: Path) -> None:
    wav_path = _make_wav(tmp_path / "word_dosage.wav")
    audio = validate_audio_file(wav_path)

    payload = GeminiExtractionPayload(
        transcript_text="Prescribe Paracetamol 500 mg, one tablet twice daily after food for five days.",
        language="en",
        is_audible=True,
        medicines=[
            GeminiExtractedMedicine(
                generic_name="Paracetamol",
                recognized_name="Paracetamol",
                strength="500 mg",
                dosage="one tablet",
                frequency="twice daily",
                timing="after food",
                duration="5 days",
            )
        ],
    )

    mock_client = _mock_gemini_client(SimpleNamespace(parsed=payload, text="{}"))
    cfg = VoiceifyConfig(api_key="AIzaDummyTestKey1234567890", load_env=False)
    provider = GeminiProvider(cfg, client=mock_client)

    result = PrescriptionExtractor().build_result(
        provider.process_audio(audio), input_type="audio", audio=audio
    )
    med = result.prescription.medicines[0]
    assert med.dosage == "1 tablet"
    assert med.quantity == 10
    assert med.quantity_status == "derived"


def test_silent_wav_raises_transcription_error_without_calling_model(
    tmp_path: Path,
) -> None:
    silent_path = _make_silence_wav(tmp_path / "pure_silence.wav")
    audio = validate_audio_file(silent_path)
    assert audio.diagnostics is not None
    assert audio.diagnostics.is_silent is True

    mock_client = MagicMock()
    cfg = VoiceifyConfig(api_key="AIzaDummyTestKey1234567890", load_env=False)
    provider = GeminiProvider(cfg, client=mock_client)

    with pytest.raises(TranscriptionError):
        provider.process_audio(audio)

    assert mock_client.models.generate_content.call_count == 0


def test_noise_only_wav_raises_transcription_error_even_with_non_empty_model_text(
    tmp_path: Path,
) -> None:
    noise_path = _make_noise_wav(tmp_path / "noise_only.wav")
    audio = validate_audio_file(noise_path)
    assert audio.diagnostics is not None
    assert audio.diagnostics.is_silent is False
    assert audio.diagnostics.has_speech_like_signal is False

    # Simulate Gemini returning a non-empty placeholder or noise description
    payload = GeminiExtractionPayload(
        transcript_text="[low humming noise]",
        is_audible=True,
        medicines=[],
    )
    mock_client = _mock_gemini_client(SimpleNamespace(parsed=payload, text="{}"))
    cfg = VoiceifyConfig(api_key="AIzaDummyTestKey1234567890", load_env=False)
    provider = GeminiProvider(cfg, client=mock_client)

    with pytest.raises(TranscriptionError):
        provider.process_audio(audio)


def test_speech_like_audio_with_only_inaudible_markers_raises_transcription_error(
    tmp_path: Path,
) -> None:
    wav_path = _make_wav(tmp_path / "unintelligible.wav")
    audio = validate_audio_file(wav_path)

    payload = GeminiExtractionPayload(
        transcript_text="[inaudible] (static)",
        is_audible=True,
        medicines=[],
    )
    mock_client = _mock_gemini_client(SimpleNamespace(parsed=payload, text="{}"))
    cfg = VoiceifyConfig(api_key="AIzaDummyTestKey1234567890", load_env=False)
    provider = GeminiProvider(cfg, client=mock_client)

    with pytest.raises(TranscriptionError):
        provider.process_audio(audio)


def test_partially_intelligible_speech_is_preserved_with_uncertainties(
    tmp_path: Path,
) -> None:
    wav_path = _make_wav(tmp_path / "partial_speech.wav")
    audio = validate_audio_file(wav_path)

    payload = GeminiExtractionPayload(
        transcript_text="Take [inaudible] 500 mg twice daily for five days.",
        language="en",
        is_audible=True,
        medicines=[
            GeminiExtractedMedicine(
                generic_name=None,
                recognized_name="[inaudible]",
                strength="500 mg",
                frequency="twice daily",
                duration="5 days",
                uncertainties=[
                    GeminiUncertainty(
                        field="generic_name",
                        reason="Medicine name obscured by background noise.",
                        original_text="[inaudible]",
                    )
                ],
            )
        ],
    )
    mock_client = _mock_gemini_client(SimpleNamespace(parsed=payload, text="{}"))
    cfg = VoiceifyConfig(api_key="AIzaDummyTestKey1234567890", load_env=False)
    provider = GeminiProvider(cfg, client=mock_client)

    result = PrescriptionExtractor().build_result(
        provider.process_audio(audio), input_type="audio", audio=audio
    )
    assert result.status == "pending_doctor_review"
    assert "500 mg" in result.transcript.text
    assert result.prescription.medicines[0].generic_name is None
    assert len(result.prescription.medicines[0].uncertainties) == 1


def test_non_medicine_clinical_speech_is_not_rejected(tmp_path: Path) -> None:
    wav_path = _make_wav(tmp_path / "clinical_advice.wav")
    audio = validate_audio_file(wav_path)

    payload = GeminiExtractionPayload(
        transcript_text="Patient reports mild headache. Advise rest and adequate hydration.",
        language="en",
        is_audible=True,
        medicines=[],
        general_instructions="Advise rest and adequate hydration.",
    )
    mock_client = _mock_gemini_client(SimpleNamespace(parsed=payload, text="{}"))
    cfg = VoiceifyConfig(api_key="AIzaDummyTestKey1234567890", load_env=False)
    provider = GeminiProvider(cfg, client=mock_client)

    result = PrescriptionExtractor().build_result(
        provider.process_audio(audio), input_type="audio", audio=audio
    )
    assert result.transcript.text.startswith("Patient reports mild headache")
    assert result.prescription.general_instructions == "Advise rest and adequate hydration."
    assert result.status == "pending_doctor_review"


def test_large_audio_uses_files_api_and_cleans_up_remote_file(tmp_path: Path) -> None:
    wav_path = _make_wav(tmp_path / "large.wav")
    audio = validate_audio_file(wav_path)

    payload = GeminiExtractionPayload(
        transcript_text="Prescribe Paracetamol 500 mg once daily for 3 days.",
        language="en",
        is_audible=True,
        medicines=[
            GeminiExtractedMedicine(
                generic_name="Paracetamol",
                recognized_name="Paracetamol",
                strength="500 mg",
                dosage="1 tablet",
                frequency="once daily",
                duration="3 days",
            )
        ],
    )
    uploaded_obj = SimpleNamespace(name="files/temp-audio-123", uri="https://example.invalid/f")
    mock_client = _mock_gemini_client(SimpleNamespace(parsed=payload, text="{}"))
    mock_client.files.upload.return_value = uploaded_obj

    # Force Files API path by setting inline limit smaller than the test WAV file.
    cfg = VoiceifyConfig(
        api_key="AIzaDummyTestKey1234567890",
        inline_audio_max_bytes=10,
        load_env=False,
    )
    provider = GeminiProvider(cfg, client=mock_client)
    resp = provider.process_audio(audio)

    assert resp.upload_method == "files_api"
    mock_client.files.upload.assert_called_once()
    mock_client.files.delete.assert_called_once_with(name="files/temp-audio-123")
