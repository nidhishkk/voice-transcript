"""Prompts, system instructions, and Gemini structured output schema."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

REQUIRED_SYSTEM_INSTRUCTION = (
    "You are a medical speech understanding and prescription information extraction "
    "system. Your responsibility is to accurately transcribe the doctor's spoken words "
    "and extract only the prescription information explicitly supported by the audio. "
    "Do not prescribe medicines, recommend treatments, invent missing values, or "
    "silently correct uncertain medicine names. Preserve ambiguity and mark uncertain "
    "fields for doctor verification."
)

TEXT_SYSTEM_INSTRUCTION = (
    "You are a medical speech understanding and prescription information extraction "
    "system. Your responsibility is to accurately transcribe the doctor's spoken words "
    "and extract only the prescription information explicitly supported by the audio. "
    "When given text instead of audio, treat the input text as the doctor's verbatim "
    "dictation and extract only prescription information explicitly supported by that "
    "text. Do not prescribe medicines, recommend treatments, invent missing values, or "
    "silently correct uncertain medicine names. Preserve ambiguity and mark uncertain "
    "fields for doctor verification."
)


class GeminiUncertainty(BaseModel):
    """Structured uncertainty item returned by Gemini."""

    field: str = Field(
        description="Prescription field that is unclear, ambiguous, or needs verification."
    )
    reason: str = Field(
        description="Why this field is uncertain (e.g., unclear pronunciation, ambiguous dosing)."
    )
    original_text: str | None = Field(
        default=None,
        description="Exact spoken phrase or segment that caused the uncertainty.",
    )
    candidates: list[str] = Field(
        default_factory=list,
        description="Possible interpretations without silently choosing one.",
    )


class GeminiCorrection(BaseModel):
    """Traceable self-correction made by the doctor during dictation."""

    field: str = Field(
        description="Field that the doctor corrected (e.g. 'strength', 'dosage', 'frequency')."
    )
    previous_value: str | None = Field(
        default=None,
        description="Value stated prior to the doctor's correction.",
    )
    corrected_value: str | None = Field(
        default=None,
        description="Final value stated after the correction.",
    )
    transcript_excerpt: str | None = Field(
        default=None,
        description="Verbatim excerpt showing the original statement and correction.",
    )
    notes: str | None = Field(
        default=None,
        description="Brief factual note describing the self-correction.",
    )


class GeminiExtractedMedicine(BaseModel):
    """Structured extraction for a single medicine from Gemini."""

    generic_name: str | None = Field(
        default=None,
        description=(
            "Generic medicine name if clearly identifiable; null if unclear or only a "
            "brand/ambiguous term was spoken without reliable generic identification."
        ),
    )
    brand_name: str | None = Field(
        default=None,
        description="Brand name if explicitly spoken by the doctor, otherwise null.",
    )
    recognized_name: str | None = Field(
        default=None,
        description="Exact medicine name wording as spoken/written by the doctor.",
    )
    strength: str | None = Field(
        default=None,
        description="Standardized strength with unit if spoken (e.g. '500 mg'), else null.",
    )
    dosage: str | None = Field(
        default=None,
        description="Single-dose amount and form if stated (e.g. '1 tablet', '5 ml'), else null.",
    )
    frequency: str | None = Field(
        default=None,
        description="Dosing frequency if stated (e.g. 'twice daily', 'once daily'), else null.",
    )
    timing: str | None = Field(
        default=None,
        description="Timing relative to meals/time of day if stated (e.g. 'after food'), else null.",
    )
    duration: str | None = Field(
        default=None,
        description="Treatment duration if stated (e.g. '5 days', '7 days'), else null.",
    )
    route: str | None = Field(
        default=None,
        description="Route of administration ONLY if explicitly stated (e.g. 'oral'), else null.",
    )
    quantity: float | None = Field(
        default=None,
        description=(
            "Total dispensed quantity if explicitly stated OR if dosage count, daily "
            "frequency, and duration in days make the calculation unambiguous. Else null."
        ),
    )
    quantity_status: Literal["explicit", "derived", "unknown"] = Field(
        default="unknown",
        description=(
            "'explicit' if total quantity was stated directly, 'derived' if calculated "
            "unambiguously from dosage*frequency*duration, or 'unknown' if quantity is null."
        ),
    )
    additional_instructions: str | None = Field(
        default=None,
        description="Any additional medicine-specific instructions explicitly stated, else null.",
    )
    missing_fields: list[str] = Field(
        default_factory=list,
        description=(
            "List of omitted core fields among: generic_name, strength, dosage, "
            "frequency, duration, route."
        ),
    )
    uncertainties: list[GeminiUncertainty] = Field(
        default_factory=list,
        description="Any uncertain, mumbled, or ambiguous details for this medicine.",
    )
    corrections: list[GeminiCorrection] = Field(
        default_factory=list,
        description="Traceable self-corrections spoken by the doctor for this medicine.",
    )


class GeminiExtractionPayload(BaseModel):
    """Combined transcript and prescription extraction payload returned in a single Gemini call."""

    transcript_text: str = Field(
        description=(
            "Accurate verbatim transcript of the doctor's spoken words, preserving "
            "self-corrections and uncertainty markers. Empty string if silent/inaudible."
        )
    )
    language: str | None = Field(
        default=None,
        description="Detected language code or name (e.g. 'en'), or null if silent.",
    )
    is_audible: bool = Field(
        default=True,
        description="False if audio is silent, noise-only, or completely unintelligible.",
    )
    has_self_corrections: bool = Field(
        default=False,
        description="True if the doctor corrected an earlier stated value during dictation.",
    )
    correction_notes: list[str] = Field(
        default_factory=list,
        description="Brief notes describing any self-corrections in the transcript.",
    )
    medicines: list[GeminiExtractedMedicine] = Field(
        default_factory=list,
        description="Independent structured entry for each medicine mentioned.",
    )
    general_instructions: str | None = Field(
        default=None,
        description="Any general non-medicine-specific instructions explicitly stated, else null.",
    )


AUDIO_EXTRACTION_PROMPT = """Analyze the attached doctor's audio recording and perform both transcription and structured prescription extraction in this single response.

Rules you MUST follow strictly:
1. Verbatim Transcription:
   - Set `transcript_text` to an accurate verbatim transcript of what the doctor said.
   - If the audio contains only silence, static, humming, tones, or background noise with NO intelligible human speech, you MUST set `is_audible` to false, `transcript_text` to "", and `medicines` to []. Do NOT write sound descriptions like "[background noise]" or "[humming]" as a transcript with `is_audible = true`.
   - If intelligible human speech is present (even if partially obscured by background noise, or even if the doctor dictates clinical notes without naming a medicine), set `is_audible` to true, transcribe the intelligible words, mark unclear spans as "[inaudible]", and record uncertainties.
   - If the doctor self-corrects (for example, changing a dose, strength, frequency, or medicine), preserve BOTH the original statement and the correction in `transcript_text`, set `has_self_corrections` to true, and log the change in `corrections` on the affected medicine (and in `correction_notes`).
2. Independent Medicine Entries:
   - Extract each medicine into its own item in `medicines`.
3. Never Invent Missing Information:
   - Leave unmentioned fields as `null` (`None`). Do NOT guess `route` (e.g. do not assume "oral" unless spoken), `strength`, `frequency`, `duration`, `timing`, or `brand_name`.
   - Record omitted core fields (from `generic_name`, `strength`, `dosage`, `frequency`, `duration`, `route`) in `missing_fields`.
4. Quantity Rules:
   - If total dispensed quantity is explicitly stated, set `quantity` and `quantity_status = "explicit"`.
   - Only set `quantity_status = "derived"` when dosage unit count, daily frequency, and duration in days make the total count mathematically unambiguous (e.g. 1 tablet twice daily for 5 days = 10). Otherwise leave `quantity = null` and `quantity_status = "unknown"`.
5. Preserve Ambiguity:
   - If a medicine name, strength, or dose is mumbled, partially inaudible, or phonetically ambiguous, preserve `recognized_name` as heard, do NOT silently substitute a similar drug, and add an entry to `uncertainties` for doctor verification."""


def build_text_extraction_prompt(text: str) -> str:
    """Build the extraction prompt for text-only prescription extraction."""
    return (
        "Extract structured prescription information from the following doctor's dictation text.\n\n"
        "Rules you MUST follow strictly:\n"
        "1. Set `transcript_text` to the exact input dictation text, `is_audible` to true, and `language` if apparent.\n"
        "2. If the dictation contains a self-correction (e.g. changing a previously stated dosage or strength), "
        "set `has_self_corrections` to true, record the final corrected value in the medicine field, and add a "
        "traceable `corrections` entry preserving `previous_value` and `corrected_value`.\n"
        "3. Extract each medicine as an independent object in `medicines`.\n"
        "4. Never invent missing information. Leave unstated fields (such as `route`, `timing`, `brand_name`, "
        "`strength`, `frequency`, `duration`) as `null` and list omitted core fields in `missing_fields`.\n"
        "5. Set `quantity_status = 'explicit'` when total quantity is stated, `'derived'` only when dosage count, "
        "frequency, and duration make calculation unambiguous, and `'unknown'` (with `quantity = null`) otherwise.\n"
        "6. Preserve ambiguity: never silently replace unclear or uncertain medicine names; record them in `uncertainties`.\n\n"
        f"Doctor's dictation:\n\"\"\"\n{text.strip()}\n\"\"\""
    )
