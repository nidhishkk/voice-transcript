"""Optional live Gemini API integration tests.

These tests are skipped unless VOICEIFY_RUN_INTEGRATION=1 and GEMINI_API_KEY
are configured (via environment variables or .env).
"""

from __future__ import annotations

import io
import os
import subprocess
import wave
from pathlib import Path

import pytest
from dotenv import load_dotenv

from voiceify import ProviderError, TranscriptionError, Voiceify, VoiceifyConfig

load_dotenv(override=False)

RUN_INTEGRATION = os.getenv("VOICEIFY_RUN_INTEGRATION") == "1" and bool(
    os.getenv("GEMINI_API_KEY")
)

_SKIP_REASON = (
    "Set VOICEIFY_RUN_INTEGRATION=1 and GEMINI_API_KEY to run live Gemini API tests."
)


def _synthesize_wav_windows(text: str, out_path: Path) -> bool:
    """Synthesize spoken English audio to a WAV file using Windows System.Speech."""
    escaped = text.replace("'", "''")
    ps_script = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        f"$s.SetOutputToWaveFile('{str(out_path)}'); "
        f"$s.Speak('{escaped}'); "
        "$s.Dispose()"
    )
    proc = subprocess.run(
        ["powershell", "-NoProfile", "-Command", ps_script],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    return proc.returncode == 0 and out_path.exists() and out_path.stat().st_size > 44


def _make_unclear_noise_wav(out_path: Path, duration_seconds: float = 1.5) -> Path:
    """Create a synthetic low-level noisy/inaudible WAV file."""
    import math
    import struct

    sample_rate = 16000
    num_samples = int(sample_rate * duration_seconds)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        for i in range(num_samples):
            # Soft low-frequency hum + deterministic pseudo-noise (no intelligible speech)
            val = int(120 * math.sin(2 * math.pi * 110 * i / sample_rate) + ((i * 73) % 90 - 45))
            frames.extend(struct.pack("<h", val))
        wf.writeframes(bytes(frames))
    out_path.write_bytes(buf.getvalue())
    return out_path


@pytest.mark.integration
@pytest.mark.skipif(not RUN_INTEGRATION, reason=_SKIP_REASON)
def test_live_text_prescription_extraction() -> None:
    client = Voiceify(provider="gemini")
    result = client.extract_prescription(
        "Prescribe Paracetamol 500 mg, one tablet twice daily after food for five days."
    )

    assert result.status == "pending_doctor_review"
    assert result.prescription.status == "pending_doctor_review"
    assert len(result.prescription.medicines) == 1
    med = result.prescription.medicines[0]
    assert med.generic_name == "Paracetamol"
    assert med.strength == "500 mg"
    assert med.dosage == "1 tablet"
    assert med.frequency and "twice" in med.frequency.lower()
    assert med.timing and "after" in med.timing.lower()
    assert med.duration and "5" in med.duration
    assert med.quantity == 10
    assert med.quantity_status == "derived"


@pytest.mark.integration
@pytest.mark.skipif(not RUN_INTEGRATION, reason=_SKIP_REASON)
def test_live_audio_two_medicines_prescription(tmp_path: Path) -> None:
    wav_path = tmp_path / "doctor_two_medicines.wav"
    spoken_text = (
        "Prescribe Paracetamol 500 milligrams, one tablet twice daily after food "
        "for five days. Also prescribe Vitamin C 500 milligrams, one tablet once "
        "daily for seven days."
    )
    if not _synthesize_wav_windows(spoken_text, wav_path):
        pytest.skip("Windows System.Speech TTS unavailable in this environment.")

    client = Voiceify(provider="gemini")
    result = client.process_audio(wav_path)

    assert result.status == "pending_doctor_review"
    assert result.prescription.status == "pending_doctor_review"
    assert result.processing_metadata.request_count == 1
    assert result.transcript.is_audible is True
    assert "paracetamol" in result.transcript.text.lower()
    assert "vitamin c" in result.transcript.text.lower()

    assert len(result.prescription.medicines) >= 2
    meds_by_name = {
        (m.generic_name or "").lower(): m for m in result.prescription.medicines
    }

    assert "paracetamol" in meds_by_name
    para = meds_by_name["paracetamol"]
    assert para.strength and "500" in para.strength
    assert para.dosage and "1" in para.dosage
    assert para.frequency and "twice" in para.frequency.lower()
    assert para.timing and "food" in para.timing.lower()
    assert para.duration and "5" in para.duration
    assert para.quantity == 10
    assert para.quantity_status == "derived"

    assert "vitamin c" in meds_by_name
    vitc = meds_by_name["vitamin c"]
    assert vitc.strength and "500" in vitc.strength
    assert vitc.dosage and "1" in vitc.dosage
    assert vitc.frequency and "once" in vitc.frequency.lower()
    assert vitc.duration and "7" in vitc.duration
    assert vitc.quantity == 7
    assert vitc.quantity_status == "derived"


@pytest.mark.integration
@pytest.mark.skipif(not RUN_INTEGRATION, reason=_SKIP_REASON)
def test_live_audio_incomplete_dosage_does_not_invent_missing_fields(
    tmp_path: Path,
) -> None:
    wav_path = tmp_path / "doctor_incomplete.wav"
    spoken_text = "Prescribe Ibuprofen after food."
    if not _synthesize_wav_windows(spoken_text, wav_path):
        pytest.skip("Windows System.Speech TTS unavailable in this environment.")

    client = Voiceify(provider="gemini")
    result = client.process_audio(wav_path)

    assert result.status == "pending_doctor_review"
    assert len(result.prescription.medicines) == 1
    med = result.prescription.medicines[0]
    assert (med.generic_name or "").lower() == "ibuprofen"
    assert med.strength is None
    assert med.frequency is None
    assert med.duration is None
    assert med.quantity is None
    assert med.quantity_status == "unknown"
    assert {"strength", "frequency", "duration"}.issubset(set(med.missing_fields))


@pytest.mark.integration
@pytest.mark.skipif(not RUN_INTEGRATION, reason=_SKIP_REASON)
def test_live_audio_unclear_inaudible_raises_transcription_error(
    tmp_path: Path,
) -> None:
    wav_path = _make_unclear_noise_wav(tmp_path / "unclear_noise.wav")
    client = Voiceify(provider="gemini")

    with pytest.raises(TranscriptionError):
        client.process_audio(wav_path)


@pytest.mark.integration
@pytest.mark.skipif(not RUN_INTEGRATION, reason=_SKIP_REASON)
def test_live_api_invalid_key_authentication_error() -> None:
    fake_key = "AIzaInvalidTestKeyForAuthVerification00000"
    cfg = VoiceifyConfig(
        provider="gemini",
        api_key=fake_key,
        max_retries=2,
        retry_backoff_seconds=0.0,
        load_env=False,
    )
    client = Voiceify(config=cfg)

    with pytest.raises(ProviderError) as exc_info:
        client.extract_prescription("Prescribe Paracetamol 500 mg once daily.")

    assert exc_info.value.retryable is False
    assert fake_key not in str(exc_info.value)
