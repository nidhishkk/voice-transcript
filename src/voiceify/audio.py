"""Audio file validation, signal diagnostics, and Gemini-supported MIME resolution."""

from __future__ import annotations

import math
import struct
import wave
from dataclasses import dataclass
from pathlib import Path

from voiceify.exceptions import InvalidAudioError, UnsupportedAudioFormatError

# Supported audio formats documented for the Gemini API:
# https://ai.google.dev/gemini-api/docs/audio
SUPPORTED_AUDIO_EXTENSIONS: dict[str, str] = {
    ".wav": "audio/wav",
    ".mp3": "audio/mp3",
    ".aiff": "audio/aiff",
    ".aif": "audio/aiff",
    ".aac": "audio/aac",
    ".ogg": "audio/ogg",
    ".flac": "audio/flac",
    ".m4a": "audio/m4a",
    ".opus": "audio/opus",
    ".webm": "audio/webm",
}

_SILENCE_PEAK_THRESHOLD = 0.002
_SILENCE_RMS_THRESHOLD = 0.0004
_NOISE_RMS_MAX_FOR_STATIONARY = 0.015
_SPEECH_MODULATION_CV_THRESHOLD = 0.25


@dataclass(frozen=True)
class AudioDiagnostics:
    """Lightweight signal diagnostics computed from uncompressed audio where available."""

    duration_seconds: float | None = None
    rms_level: float | None = None
    peak_level: float | None = None
    frame_energy_cv: float | None = None
    is_silent: bool = False
    has_speech_like_signal: bool = True


@dataclass(frozen=True)
class ValidatedAudioFile:
    """Metadata for a validated local audio file."""

    path: Path
    extension: str
    mime_type: str
    size_bytes: int
    diagnostics: AudioDiagnostics | None = None


def _decode_pcm_mono(
    raw_frames: bytes, sample_width: int, channels: int
) -> list[float]:
    """Decode raw PCM frames into normalized mono samples in [-1.0, 1.0]."""
    frame_size = sample_width * channels
    total_frames = len(raw_frames) // frame_size
    if total_frames == 0:
        return []

    mono: list[float] = []
    if sample_width == 1:
        samples = struct.unpack(f"<{total_frames * channels}B", raw_frames[: total_frames * frame_size])
        for idx in range(0, len(samples), channels):
            avg = sum((s - 128) / 128.0 for s in samples[idx : idx + channels]) / channels
            mono.append(avg)
    elif sample_width == 2:
        samples = struct.unpack(f"<{total_frames * channels}h", raw_frames[: total_frames * frame_size])
        for idx in range(0, len(samples), channels):
            avg = sum(s / 32768.0 for s in samples[idx : idx + channels]) / channels
            mono.append(avg)
    elif sample_width == 3:
        for frame_idx in range(total_frames):
            acc = 0.0
            base = frame_idx * frame_size
            for ch in range(channels):
                offset = base + ch * 3
                val = int.from_bytes(raw_frames[offset : offset + 3], "little", signed=True)
                acc += val / 8388608.0
            mono.append(acc / channels)
    elif sample_width == 4:
        samples = struct.unpack(f"<{total_frames * channels}i", raw_frames[: total_frames * frame_size])
        for idx in range(0, len(samples), channels):
            avg = sum(s / 2147483648.0 for s in samples[idx : idx + channels]) / channels
            mono.append(avg)

    return mono


def inspect_audio_diagnostics(path: Path, extension: str) -> AudioDiagnostics:
    """Compute basic signal diagnostics for WAV files; return neutral defaults otherwise."""
    if extension != ".wav":
        return AudioDiagnostics()

    try:
        with wave.open(str(path), "rb") as wf:
            sample_rate = wf.getframerate()
            sample_width = wf.getsampwidth()
            channels = wf.getnchannels()
            nframes = wf.getnframes()
            comptype = wf.getcomptype()

            duration = (nframes / sample_rate) if sample_rate > 0 else None
            if comptype != "NONE" or sample_width not in {1, 2, 3, 4} or channels <= 0:
                return AudioDiagnostics(duration_seconds=duration)

            if nframes == 0:
                return AudioDiagnostics(
                    duration_seconds=0.0,
                    rms_level=0.0,
                    peak_level=0.0,
                    frame_energy_cv=0.0,
                    is_silent=True,
                    has_speech_like_signal=False,
                )

            raw_frames = wf.readframes(nframes)
    except (wave.Error, OSError, EOFError):
        return AudioDiagnostics()

    mono = _decode_pcm_mono(raw_frames, sample_width, channels)
    if not mono:
        return AudioDiagnostics(
            duration_seconds=0.0,
            rms_level=0.0,
            peak_level=0.0,
            frame_energy_cv=0.0,
            is_silent=True,
            has_speech_like_signal=False,
        )

    peak = max(abs(x) for x in mono)
    rms = math.sqrt(sum(x * x for x in mono) / len(mono))

    frame_len = max(1, int(sample_rate * 0.025))
    frame_rms_values: list[float] = []
    for start in range(0, len(mono) - frame_len + 1, frame_len):
        chunk = mono[start : start + frame_len]
        frame_rms_values.append(math.sqrt(sum(x * x for x in chunk) / frame_len))

    if frame_rms_values:
        mean_f = sum(frame_rms_values) / len(frame_rms_values)
        var_f = sum((x - mean_f) ** 2 for x in frame_rms_values) / len(frame_rms_values)
        cv = math.sqrt(var_f) / mean_f if mean_f > 1e-9 else 0.0
    else:
        cv = 0.0

    is_silent = peak < _SILENCE_PEAK_THRESHOLD or rms < _SILENCE_RMS_THRESHOLD
    has_speech_like_signal = (not is_silent) and (
        rms >= _NOISE_RMS_MAX_FOR_STATIONARY or cv >= _SPEECH_MODULATION_CV_THRESHOLD
    )

    return AudioDiagnostics(
        duration_seconds=round(duration, 3) if duration is not None else None,
        rms_level=round(rms, 6),
        peak_level=round(peak, 6),
        frame_energy_cv=round(cv, 4),
        is_silent=is_silent,
        has_speech_like_signal=has_speech_like_signal,
    )


def validate_audio_file(audio_path: str | Path) -> ValidatedAudioFile:
    """Validate that an audio file exists, is non-empty, readable, and supported.

    Args:
        audio_path: Path to the local audio recording.

    Returns:
        ValidatedAudioFile containing resolved path, extension, MIME type, size, and diagnostics.

    Raises:
        InvalidAudioError: If the path does not exist, is not a file, or is empty/unreadable.
        UnsupportedAudioFormatError: If the audio format extension is not supported.
    """
    if not audio_path or (isinstance(audio_path, str) and not audio_path.strip()):
        raise InvalidAudioError("Audio file path cannot be empty.")

    path = Path(audio_path)

    if not path.exists():
        raise InvalidAudioError(f"Audio file does not exist: {path}")

    if not path.is_file():
        raise InvalidAudioError(f"Audio path is not a file: {path}")

    extension = path.suffix.lower()
    if not extension or extension not in SUPPORTED_AUDIO_EXTENSIONS:
        supported_list = ", ".join(sorted(SUPPORTED_AUDIO_EXTENSIONS))
        raise UnsupportedAudioFormatError(
            f"Unsupported audio format {extension or '<none>'!r} for file '{path.name}'. "
            f"Supported extensions: {supported_list}."
        )

    try:
        size_bytes = path.stat().st_size
    except OSError as exc:
        raise InvalidAudioError(f"Unable to access audio file '{path}': {exc}") from exc

    if size_bytes == 0:
        raise InvalidAudioError(f"Audio file is empty (0 bytes): {path}")

    # Verify the file can actually be opened for reading.
    try:
        with path.open("rb") as handle:
            handle.read(1)
    except OSError as exc:
        raise InvalidAudioError(f"Unable to read audio file '{path}': {exc}") from exc

    diagnostics = inspect_audio_diagnostics(path, extension)

    return ValidatedAudioFile(
        path=path,
        extension=extension,
        mime_type=SUPPORTED_AUDIO_EXTENSIONS[extension],
        size_bytes=size_bytes,
        diagnostics=diagnostics,
    )
