# Voiceify — Gemini-Powered Voice-to-Prescription Python SDK

Voiceify is a modular Python SDK that converts a doctor's spoken audio recording—or direct dictation text—into a structurally validated, structured prescription draft using Google's official Gen AI Python SDK (`google-genai`).

**Doctor's Audio -> Gemini AI -> Structured Medical Prescription**

> **Important:** Voiceify is a clinical documentation extraction aid. It is **not** a medical device, does not prescribe or recommend treatments, and is **not** published on PyPI. Every extracted prescription is marked `pending_doctor_review` and must be verified by a licensed clinician.

---

## Features

- **Single-Request Audio Processing:** Sends audio once to a multimodal Gemini model (`gemini-3.8-flash` by default) using structured JSON output (`response_schema`) to generate both the verbatim transcript and extracted prescription data in one integrated call.
- **Broad Audio Format Support:** Validates `.wav`, `.mp3`, `.aiff`, `.aif`, `.aac`, `.ogg`, `.flac`, `.m4a`, `.opus`, and `.webm` files, using inline bytes for smaller recordings and the Gemini Files API (with automatic remote cleanup) for larger files.
- **Text-Only Extraction:** Supports `extract_prescription(text)` for developers bringing their own speech-to-text pipeline.
- **Traceable Self-Corrections:** Preserves original dictation alongside self-corrections (e.g., when a doctor revises a strength or dosage mid-sentence).
- **Safety-First Medicine Normalization:** Standardizes generic names, brands, aliases, and common speech variations against a sample local reference database without silently substituting look-alike or ambiguous drug names.
- **Unambiguous Quantity Derivation:** Distinguishes `explicit`, `derived`, and `unknown` quantities, deriving totals only when dosage unit count, frequency, and duration in days are mathematically unambiguous.
- **Structural Validation & Draft Invariants:** Exposes `validate_prescription()` returning structural errors, warnings, missing-field summaries, and uncertainty counts. This checks schema/quantity invariants only and does **not** perform clinical verification.
- **Reference-Data Verification (Optional):** Exposes `verify_prescription()` via `MedicineVerifier` to compare extracted medicine names and strengths strictly against supplied reference records (`SAMPLE_MEDICINE_DATABASE` by default), without modifying extracted fields or substituting medicines.

---

## Architecture

```text
voiceify/
├── src/voiceify/
│   ├── __init__.py          # Public SDK exports
│   ├── client.py            # Voiceify client (process_audio, extract_prescription, validate_prescription)
│   ├── config.py            # Environment & .env configuration (API keys excluded from logs/repr)
│   ├── audio.py             # File validation & Gemini-supported MIME mapping
│   ├── exceptions.py        # Custom exception hierarchy + secret redaction
│   ├── providers/
│   │   ├── base.py          # Abstract provider interface
│   │   └── gemini.py        # google-genai integration (inline/Files API, retries, timeouts)
│   ├── extraction/
│   │   ├── prompts.py       # Safety-constrained system instructions & Gemini extraction schema
│   │   └── extractor.py     # Quantity derivation verification, normalization & result assembly
│   ├── schemas/
│   │   └── prescription.py  # Pydantic models (PrescriptionResult, Medicine, Transcript, etc.)
│   ├── medicines/
│   │   ├── database.py      # Small sample reference database for testing/normalization
│   │   └── normalizer.py    # Non-substituting medicine name standardizer
│   ├── validation/
│   │   └── validator.py     # Structural and draft-invariant validator (not clinical verification)
│   └── verification/
│       └── medicine_verifier.py # Reference-data comparison service (MedicineVerifier)
├── tests/                   # Unit & optional integration tests
├── examples/                # Sample audio and text scripts
├── .env.example
├── pyproject.toml
├── README.md
└── LICENSE
```

---

## Prerequisites & Installation

Requires **Python 3.11 or higher** and a Google Gemini API key for live calls.

Create and activate a virtual environment, then install the package locally in editable mode from the repository root:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux:        source .venv/bin/activate

pip install -e .
```

To include development and packaging dependencies (`pytest`, `build`):

```bash
pip install -e ".[dev]"
```

---

## Supported Audio Formats

Voiceify validates audio files before sending them to Gemini (`voiceify.audio.SUPPORTED_AUDIO_EXTENSIONS`):

| Extension | MIME Type |
|---|---|
| `.wav` | `audio/wav` |
| `.mp3` | `audio/mp3` |
| `.m4a` | `audio/m4a` |
| `.flac` | `audio/flac` |
| `.ogg` | `audio/ogg` |
| `.opus` | `audio/opus` |
| `.aac` | `audio/aac` |
| `.aiff` / `.aif` | `audio/aiff` |
| `.webm` | `audio/webm` |

- Files **<= 20 MB** are sent inline via `types.Part.from_bytes`.
- Files **> 20 MB** are uploaded via the Gemini Files API (`client.files.upload`) and automatically deleted after processing (`client.files.delete`).
- Uncompressed PCM `.wav` recordings also undergo local signal diagnostics (silence and stationary-noise checks) prior to accepting a transcription.

---

## Gemini API Key Configuration

Voiceify reads `GEMINI_API_KEY` (and optional `GEMINI_MODEL`) from environment variables or a local `.env` file via `python-dotenv`.

1. Copy `.env.example` to `.env`:

```bash
cp .env.example .env
```

2. Set your key and a verified audio-capable Gemini model ID (`gemini-3.8-flash`, `gemini-3.5-flash-lite`, or `gemini-4-hydrogen`). Note that `VoiceifyConfig` defaults to `gemini-3.8-flash`, while `.env.example` sets `gemini-3.5-flash-lite` for lower latency and higher Free Tier throughput:

```env
GEMINI_API_KEY=your_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
```

Alternatively, pass `api_key` directly when initializing `Voiceify` (never commit API keys to source control).

---

## Usage Examples

### Audio-to-Prescription

```python
from voiceify import Voiceify

voiceify = Voiceify(
    provider="gemini",
    api_key="YOUR_GEMINI_API_KEY",  # Or omit to read GEMINI_API_KEY from env/.env
)

result = voiceify.process_audio("doctor_recording.wav")

print(result.transcript)
print(result.prescription.model_dump_json(indent=2))
print(result.status)  # "pending_doctor_review"
print(result.processing_metadata)
```

See also [examples/audio_to_prescription.py](examples/audio_to_prescription.py).

### Text-to-Prescription

```python
from voiceify import Voiceify

voiceify = Voiceify(provider="gemini")

result = voiceify.extract_prescription(
    "Prescribe Paracetamol 500 mg, one tablet twice daily after food for five days. "
    "Also prescribe Vitamin C 500 mg, one tablet once daily for seven days."
)

validation = voiceify.validate_prescription(result)
print("Valid:", validation.is_valid)
print("Warnings:", validation.warnings)
```

See also [examples/text_to_prescription.py](examples/text_to_prescription.py).

---

## Output Schema

`process_audio()` and `extract_prescription()` return a `PrescriptionResult` exposing:

- `result.transcript` (`Transcript`): `text`, `language`, `is_audible`, `has_self_corrections`, `correction_notes`, `source`
- `result.prescription` (`Prescription`):
  - `medicines` (`list[Medicine]`): `generic_name`, `brand_name`, `recognized_name`, `strength`, `dosage`, `frequency`, `timing`, `duration`, `route`, `quantity`, `quantity_status` (`"explicit" | "derived" | "unknown"`), `additional_instructions`, `missing_fields`, `uncertainties`, `corrections`, `normalization_status`, `normalization_notes`
  - `status`: `"pending_doctor_review"`
  - `general_instructions`, `corrections`
- `result.status`: `"pending_doctor_review"`
- `result.processing_metadata` (`ProcessingMetadata`): `provider`, `model`, `input_type`, `audio_format`, `audio_mime_type`, `audio_bytes`, `upload_method`, `request_count`, `latency_ms`, `processed_at`, `sdk_version`
- `result.validation` (`ValidationResult`)

Example `result.prescription` JSON:

```json
{
  "medicines": [
    {
      "generic_name": "Paracetamol",
      "brand_name": null,
      "recognized_name": "Paracetamol",
      "strength": "500 mg",
      "dosage": "1 tablet",
      "frequency": "twice daily",
      "timing": "after food",
      "duration": "5 days",
      "route": null,
      "quantity": 10,
      "quantity_status": "derived",
      "additional_instructions": null,
      "missing_fields": ["route"],
      "uncertainties": [],
      "corrections": [],
      "normalization_status": "matched_generic",
      "normalization_notes": "Matched generic medicine 'Paracetamol'."
    }
  ],
  "status": "pending_doctor_review",
  "general_instructions": null,
  "corrections": []
}
```

---

## Error Handling

All SDK exceptions inherit from `VoiceifyError` and redact any API key patterns from messages:

- `InvalidAudioError` — missing file path, non-file path, unreadable file, or 0-byte audio file.
- `UnsupportedAudioFormatError` — unsupported audio file extension.
- `ProviderError` — Gemini API errors, authentication failures, timeouts, or quota limits (`429`).
- `TranscriptionError` — audio is silent, empty, or inaudible.
- `ExtractionError` — malformed/invalid JSON response from the model or empty text input.
- `PrescriptionValidationError` — structural or draft-invariant failure (e.g., when calling `validate_prescription(..., strict=True)`).

---

## Testing

Unit tests mock the Gemini client and do **not** require a live `GEMINI_API_KEY`:

```bash
pytest -m "not integration" -v
```

To run all tests (integration tests skip automatically unless enabled):

```bash
pytest -v
```

To run optional live Gemini API integration tests:

```bash
VOICEIFY_RUN_INTEGRATION=1 GEMINI_API_KEY=your_key pytest -m integration -v
```

---

## Medical Safety Limitations & Validation Scope

- **Structural validation vs. clinical review:** `validate_prescription()` checks schema integrity, `pending_doctor_review` status, name presence, and quantity/status consistency only. `verify_prescription()` compares extracted values strictly against supplied reference records (and never invents strengths). Neither method performs clinical verification, drug-interaction screening, or medical decision-making.
- Voiceify only transcribes and structures instructions explicitly supported by the doctor's audio or text.
- It **never** recommends medicines, generates treatment plans, guesses missing dosages/routes/strengths, or substitutes similar-sounding drug names.
- All outputs carry `status="pending_doctor_review"` and require review and approval by a licensed clinician before any clinical or dispensing action.
- The bundled `SAMPLE_MEDICINE_DATABASE` is a small 18-entry sample dataset for testing and demonstration only; it is not a complete clinical formulary.
- Clinical accuracy has not been certified against a medically reviewed benchmark dataset; use only synthetic or de-identified recordings during development and testing.

---

## Development & Packaging

Build wheel and source distributions locally:

```bash
python -m pip install build
python -m build
```

Contributions should keep provider logic, schemas, medicine normalization, and validation cleanly separated and include unit tests with mocked provider responses.
