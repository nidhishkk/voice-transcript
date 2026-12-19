"""Tests for the public Voiceify SDK client."""

from __future__ import annotations

import io
import wave
from pathlib import Path

import pytest

from voiceify import (
    ExtractionError,
    InvalidAudioError,
    UnsupportedAudioFormatError,
    Voiceify,
)
from voiceify.audio import ValidatedAudioFile
from voiceify.extraction import GeminiExtractedMedicine, GeminiExtractionPayload
from voiceify.providers.base import BaseProvider, ProviderExtractionResponse


class FakeProvider(BaseProvider):
    """Deterministic fake provider for end-to-end Voiceify client tests."""

    name = "gemini"

    def __init__(self, payload: GeminiExtractionPayload) -> None:
        self._payload = payload
        self.calls: list[str] = []

    def process_audio(self, audio: ValidatedAudioFile) -> ProviderExtractionResponse:
        self.calls.append(f"audio:{audio.path.name}")
        return ProviderExtractionResponse(
            payload=self._payload,
            provider="gemini",
            model="gemini-3.8-flash",
            upload_method="inline",
            request_count=1,
            latency_ms=12.5,
        )

    def extract_from_text(self, text: str) -> ProviderExtractionResponse:
        self.calls.append(f"text:{text}")
        return ProviderExtractionResponse(
            payload=self._payload,
            provider="gemini",
            model="gemini-3.8-flash",
            upload_method="none",
            request_count=1,
            latency_ms=8.0,
        )


def _create_valid_wav(path: Path) -> Path:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x01\x02" * 800)
    path.write_bytes(buf.getvalue())
    return path


def test_process_audio_valid_wav_file(tmp_path: Path) -> None:
    wav_path = _create_valid_wav(tmp_path / "doctor_recording.wav")
    payload = GeminiExtractionPayload(
        transcript_text="Prescribe Paracetamol 500 mg, one tablet twice daily after food for five days.",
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
            )
        ],
    )
    fake_provider = FakeProvider(payload)
    client = Voiceify(api_key="AIzaDummyKey1234567890", provider_instance=fake_provider)

    result = client.process_audio(wav_path)

    assert fake_provider.calls == ["audio:doctor_recording.wav"]
    assert result.status == "pending_doctor_review"
    assert result.transcript.source == "audio"
    assert result.prescription.medicines[0].generic_name == "Paracetamol"
    assert result.prescription.medicines[0].quantity == 10
    assert result.processing_metadata.audio_format == ".wav"
    assert result.validation is not None
    assert result.validation.is_valid is True


def test_invalid_audio_file_path_raises_error(tmp_path: Path) -> None:
    client = Voiceify(
        api_key="AIzaDummyKey1234567890",
        provider_instance=FakeProvider(GeminiExtractionPayload(transcript_text="")),
    )

    with pytest.raises(InvalidAudioError):
        client.process_audio(tmp_path / "nonexistent.wav")

    # 0-byte audio file also raises InvalidAudioError
    empty_wav = tmp_path / "empty.wav"
    empty_wav.write_bytes(b"")
    with pytest.raises(InvalidAudioError):
        client.process_audio(empty_wav)


def test_unsupported_audio_format_raises_error(tmp_path: Path) -> None:
    bad_file = tmp_path / "notes.txt"
    bad_file.write_text("not audio", encoding="utf-8")

    client = Voiceify(
        api_key="AIzaDummyKey1234567890",
        provider_instance=FakeProvider(GeminiExtractionPayload(transcript_text="")),
    )

    with pytest.raises(UnsupportedAudioFormatError):
        client.process_audio(bad_file)


def test_text_only_prescription_extraction_works_without_audio() -> None:
    payload = GeminiExtractionPayload(
        transcript_text="Give Paracetamol 500 mg, one tablet twice daily after food for five days.",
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
            )
        ],
    )
    fake_provider = FakeProvider(payload)
    client = Voiceify(api_key="AIzaDummyKey1234567890", provider_instance=fake_provider)

    result = client.extract_prescription(
        "Give Paracetamol 500 mg, one tablet twice daily after food for five days."
    )

    assert result.transcript.source == "text"
    assert result.processing_metadata.input_type == "text"
    assert result.processing_metadata.upload_method == "none"
    assert result.prescription.medicines[0].quantity == 10
    assert result.prescription.medicines[0].quantity_status == "derived"
    assert result.status == "pending_doctor_review"

    validation = client.validate_prescription(result)
    assert validation.is_valid is True


def test_empty_text_extraction_raises_error() -> None:
    client = Voiceify(
        api_key="AIzaDummyKey1234567890",
        provider_instance=FakeProvider(GeminiExtractionPayload(transcript_text="")),
    )

    with pytest.raises(ExtractionError):
        client.extract_prescription("   ")
