"""Pydantic data models for structured prescriptions, transcripts, and validation."""

from __future__ import annotations

from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version as _pkg_version
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


def _sdk_version() -> str:
    try:
        return _pkg_version("voiceify")
    except PackageNotFoundError:
        return "0.1.0"

QuantityStatus = Literal["explicit", "derived", "unknown"]
ReviewStatus = Literal["pending_doctor_review"]
NormalizationStatus = Literal[
    "matched_generic",
    "matched_brand",
    "matched_alias",
    "fuzzy_uncertain",
    "unmatched",
    "not_run",
]
VerificationStatus = Literal[
    "verified_against_reference",
    "needs_verification",
    "not_found_in_reference",
    "ambiguous",
    "not_assessed",
]


class Uncertainty(BaseModel):
    """Represents an ambiguous or uncertain detail flagged for doctor review."""

    model_config = ConfigDict(extra="forbid")

    field: str = Field(
        description="Name of the prescription field that is ambiguous or uncertain."
    )
    reason: str = Field(
        description="Human-readable explanation of why the field is uncertain."
    )
    original_text: str | None = Field(
        default=None,
        description="Original spoken or written phrase associated with this uncertainty.",
    )
    candidates: list[str] = Field(
        default_factory=list,
        description="Possible candidate interpretations without automatic substitution.",
    )


class CorrectionRecord(BaseModel):
    """Traceable record of a doctor self-correction during dictation."""

    model_config = ConfigDict(extra="forbid")

    field: str = Field(
        description="Field that was corrected (e.g. 'strength', 'dosage', 'frequency')."
    )
    previous_value: str | None = Field(
        default=None,
        description="Previously stated value before the doctor corrected it.",
    )
    corrected_value: str | None = Field(
        default=None,
        description="Final value stated after the correction.",
    )
    transcript_excerpt: str | None = Field(
        default=None,
        description="Relevant transcript excerpt showing the self-correction.",
    )
    notes: str | None = Field(
        default=None,
        description="Additional context about how the correction was resolved.",
    )


class Medicine(BaseModel):
    """Structured representation of a single prescribed medicine."""

    model_config = ConfigDict(extra="forbid")

    generic_name: str | None = Field(
        default=None,
        description="Standardized generic medicine name, if identifiable.",
    )
    brand_name: str | None = Field(
        default=None,
        description="Brand name if explicitly stated or reliably mapped.",
    )
    recognized_name: str | None = Field(
        default=None,
        description="Original medicine wording recognized from the doctor's input.",
    )
    strength: str | None = Field(
        default=None,
        description="Medicine strength with unit (e.g. '500 mg'), or null if omitted.",
    )
    dosage: str | None = Field(
        default=None,
        description="Single-dose amount and form (e.g. '1 tablet', '5 ml'), or null.",
    )
    frequency: str | None = Field(
        default=None,
        description="Dosing frequency (e.g. 'twice daily'), or null if omitted.",
    )
    timing: str | None = Field(
        default=None,
        description="Administration timing relative to meals/day (e.g. 'after food').",
    )
    duration: str | None = Field(
        default=None,
        description="Treatment duration (e.g. '5 days'), or null if omitted.",
    )
    route: str | None = Field(
        default=None,
        description="Route of administration if stated (e.g. 'oral', 'topical'), or null.",
    )
    quantity: int | float | None = Field(
        default=None,
        description="Total dispensed quantity if explicitly stated or unambiguously derived.",
    )
    quantity_status: QuantityStatus = Field(
        default="unknown",
        description="Whether quantity was 'explicit', 'derived', or 'unknown'.",
    )
    additional_instructions: str | None = Field(
        default=None,
        description="Any additional clinical instructions spoken by the doctor.",
    )
    missing_fields: list[str] = Field(
        default_factory=list,
        description="List of core prescription fields not provided in the input.",
    )
    uncertainties: list[Uncertainty] = Field(
        default_factory=list,
        description="Uncertainties or ambiguities requiring doctor verification.",
    )
    corrections: list[CorrectionRecord] = Field(
        default_factory=list,
        description="Traceable self-corrections made by the doctor for this medicine.",
    )
    normalization_status: NormalizationStatus = Field(
        default="not_run",
        description="Outcome of local medicine normalization against the reference database.",
    )
    normalization_notes: str | None = Field(
        default=None,
        description="Notes produced during medicine normalization.",
    )


class Transcript(BaseModel):
    """Transcript of the doctor's spoken audio or submitted text."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(description="Verbatim transcript preserving original spoken meaning.")
    language: str | None = Field(
        default=None,
        description="Detected language code or name (e.g. 'en').",
    )
    is_audible: bool = Field(
        default=True,
        description="Whether intelligible speech was present in the recording.",
    )
    has_self_corrections: bool = Field(
        default=False,
        description="Whether the doctor corrected an earlier statement during dictation.",
    )
    correction_notes: list[str] = Field(
        default_factory=list,
        description="Notes summarizing traceable self-corrections in the transcript.",
    )
    source: Literal["audio", "text"] = Field(
        default="audio",
        description="Whether the transcript originated from audio or direct text input.",
    )

    def __str__(self) -> str:
        return self.text


class Prescription(BaseModel):
    """Structured prescription payload containing extracted medicines and review status."""

    model_config = ConfigDict(extra="forbid")

    medicines: list[Medicine] = Field(
        default_factory=list,
        description="Independent structured entries for each extracted medicine.",
    )
    status: ReviewStatus = Field(
        default="pending_doctor_review",
        description="Safety status; always 'pending_doctor_review' prior to clinician sign-off.",
    )
    general_instructions: str | None = Field(
        default=None,
        description="Non-medicine-specific instructions from the doctor, if any.",
    )
    corrections: list[CorrectionRecord] = Field(
        default_factory=list,
        description="All traceable self-corrections across the prescription.",
    )


class ProcessingMetadata(BaseModel):
    """Non-sensitive operational metadata about the extraction run."""

    model_config = ConfigDict(extra="forbid")

    provider: str = Field(description="AI provider name (e.g. 'gemini').")
    model: str = Field(description="Model identifier used for extraction.")
    input_type: Literal["audio", "text"] = Field(
        description="Type of input processed ('audio' or 'text')."
    )
    audio_format: str | None = Field(
        default=None,
        description="File extension of processed audio (e.g. '.wav'), if applicable.",
    )
    audio_mime_type: str | None = Field(
        default=None,
        description="MIME type sent to the provider for audio input.",
    )
    audio_bytes: int | None = Field(
        default=None,
        description="Size of the input audio file in bytes.",
    )
    upload_method: Literal["inline", "files_api", "none"] = Field(
        default="none",
        description="How audio was transmitted to the provider.",
    )
    request_count: int = Field(
        default=1,
        ge=1,
        description="Number of model generation requests made for this result.",
    )
    latency_ms: float | None = Field(
        default=None,
        description="End-to-end processing latency in milliseconds.",
    )
    processed_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="UTC timestamp when processing completed.",
    )
    sdk_version: str = Field(default_factory=_sdk_version, description="Voiceify SDK version.")


class ValidationResult(BaseModel):
    """Outcome of validating a structured prescription."""

    model_config = ConfigDict(extra="forbid")

    is_valid: bool = Field(
        description="True if structural and safety invariants pass without hard errors."
    )
    requires_doctor_review: bool = Field(
        default=True,
        description="Always True; extracted drafts require clinician verification.",
    )
    status: ReviewStatus = Field(
        default="pending_doctor_review",
        description="Review status of the validated prescription.",
    )
    errors: list[str] = Field(
        default_factory=list,
        description="Structural or safety errors that invalidate the prescription draft.",
    )
    warnings: list[str] = Field(
        default_factory=list,
        description="Non-fatal warnings such as missing prescription fields or uncertainties.",
    )
    missing_fields_by_medicine: dict[int, list[str]] = Field(
        default_factory=dict,
        description="Zero-based medicine index mapped to its missing fields.",
    )
    uncertainties_count: int = Field(
        default=0,
        ge=0,
        description="Total number of uncertainty items flagged across all medicines.",
    )


class MedicineVerification(BaseModel):
    """Reference-based verification outcome for a single extracted medicine."""

    model_config = ConfigDict(extra="forbid")

    medicine_index: int = Field(
        ge=0,
        description="Zero-based index of the medicine in prescription.medicines.",
    )
    status: VerificationStatus = Field(
        default="not_assessed",
        description="Verification status compared strictly against supplied reference data.",
    )
    name_consistent: bool | None = Field(
        default=None,
        description="Whether extracted medicine name is consistent with supplied reference data.",
    )
    strength_matches_reference: bool | None = Field(
        default=None,
        description=(
            "Whether extracted strength matches supplied reference strengths; "
            "null if reference strengths are unavailable or strength is missing."
        ),
    )
    dosage_frequency_consistent: bool | None = Field(
        default=None,
        description="Whether extracted dosage and frequency appear internally consistent.",
    )
    reference_strengths: list[str] = Field(
        default_factory=list,
        description="Strengths copied exclusively from supplied trusted reference data.",
    )
    warnings: list[str] = Field(
        default_factory=list,
        description="Verification warnings requiring clinician attention.",
    )
    uncertainties: list[Uncertainty] = Field(
        default_factory=list,
        description="Ambiguous or unverified items flagged during verification.",
    )
    notes: str | None = Field(
        default=None,
        description="Factual verification notes grounded only in supplied reference data.",
    )


class VerificationResult(BaseModel):
    """Aggregate result of verifying extracted medicines against supplied reference data."""

    model_config = ConfigDict(extra="forbid")

    overall_status: VerificationStatus = Field(
        default="not_assessed",
        description="Conservative aggregate status across all medicines.",
    )
    medicine_verifications: list[MedicineVerification] = Field(
        default_factory=list,
        description="Per-medicine verification results indexed to prescription.medicines.",
    )
    warnings: list[str] = Field(
        default_factory=list,
        description="Combined verification warnings across all medicines.",
    )
    uncertainties: list[Uncertainty] = Field(
        default_factory=list,
        description="Combined verification uncertainties across all medicines.",
    )
    provider: str = Field(default="gemini", description="AI provider used for verification.")
    model: str | None = Field(default=None, description="Model identifier used for verification.")
    latency_ms: float | None = Field(
        default=None,
        description="Verification request latency in milliseconds.",
    )
    requires_doctor_review: bool = Field(
        default=True,
        description="Always True; verification never approves or prescribes medication.",
    )


class PrescriptionResult(BaseModel):
    """Top-level SDK result returned by process_audio() and extract_prescription()."""

    model_config = ConfigDict(extra="forbid")

    transcript: Transcript = Field(
        description="Verbatim transcript and speech metadata."
    )
    prescription: Prescription = Field(
        description="Structured prescription containing extracted medicines."
    )
    status: ReviewStatus = Field(
        default="pending_doctor_review",
        description="Overall review status; always 'pending_doctor_review'.",
    )
    processing_metadata: ProcessingMetadata = Field(
        description="Provider, model, and timing metadata (excludes credentials)."
    )
    validation: ValidationResult | None = Field(
        default=None,
        description="Validation summary generated after extraction.",
    )
    verification: VerificationResult | None = Field(
        default=None,
        description="Optional medicine verification result against supplied reference data.",
    )
