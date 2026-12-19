"""Example: Convert a doctor's audio recording into a structured prescription."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from voiceify import Voiceify, VoiceifyError


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python examples/audio_to_prescription.py <path/to/audio.wav>")
        sys.exit(1)

    audio_path = Path(sys.argv[1])

    # Reads GEMINI_API_KEY and optional GEMINI_MODEL from environment or .env
    client = Voiceify(provider="gemini")

    try:
        result = client.process_audio(audio_path)
    except VoiceifyError as exc:
        print(f"Voiceify error: {exc}", file=sys.stderr)
        sys.exit(1)

    print("=== Transcript ===")
    print(result.transcript.text)
    print("\n=== Status ===")
    print(result.status)
    print("\n=== Structured Prescription ===")
    print(json.dumps(result.prescription.model_dump(), indent=2))
    print("\n=== Validation ===")
    if result.validation is not None:
        print(json.dumps(result.validation.model_dump(), indent=2))


if __name__ == "__main__":
    main()
