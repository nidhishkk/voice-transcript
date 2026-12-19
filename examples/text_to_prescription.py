"""Example: Extract a structured prescription from doctor dictation text."""

from __future__ import annotations

import json
import sys

from voiceify import Voiceify, VoiceifyError


def main() -> None:
    dictation = (
        "Prescribe Paracetamol 500 milligrams, one tablet twice daily after food "
        "for five days. Also prescribe Vitamin C 500 milligrams, one tablet once "
        "daily for seven days."
    )

    # Reads GEMINI_API_KEY and optional GEMINI_MODEL from environment or .env
    client = Voiceify(provider="gemini")

    try:
        result = client.extract_prescription(dictation)
    except VoiceifyError as exc:
        print(f"Voiceify error: {exc}", file=sys.stderr)
        sys.exit(1)

    print("=== Status ===")
    print(result.status)
    print("\n=== Structured Prescription ===")
    print(json.dumps(result.prescription.model_dump(), indent=2))

    validation = client.validate_prescription(result)
    print("\n=== Validation ===")
    print(json.dumps(validation.model_dump(), indent=2))


if __name__ == "__main__":
    main()
