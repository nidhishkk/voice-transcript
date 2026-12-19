"""Extraction orchestrator: quantity verification, medicine normalization, and assembly."""

from __future__ import annotations

import re

from voiceify.audio import ValidatedAudioFile
from voiceify.extraction.prompts import GeminiExtractedMedicine, GeminiExtractionPayload
from voiceify.medicines.normalizer import MedicineNormalizer
from voiceify.providers.base import ProviderExtractionResponse
from voiceify.schemas.prescription import (
    CorrectionRecord,
    Medicine,
    Prescription,
    PrescriptionResult,
    ProcessingMetadata,
    Transcript,
    Uncertainty,
)
from voiceify.validation.validator import CORE_PRESCRIPTION_FIELDS, PrescriptionValidator

_WORD_NUMBERS: dict[str, int] = {
    "one": 1,
    "a": 1,
    "an": 1,
    "single": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "twenty-one": 21,
    "twenty one": 21,
    "twenty-four": 24,
    "twenty four": 24,
    "twenty-five": 25,
    "twenty five": 25,
    "twenty-eight": 28,
    "twenty eight": 28,
    "thirty": 30,
}

_DOSAGE_UNITS_PATTERN = (
    r"(?:tablet|tablets|tab|tabs|capsule|capsules|cap|caps|pill|pills|"
    r"sachet|sachets|puff|puffs|drop|drops|lozenge|lozenges|"
    r"suppository|suppositories|ml|milliliter|milliliters|millilitre|millilitres|"
    r"l|mg|mcg|g|gram|grams|tsp|teaspoon|teaspoons|tbsp|tablespoon|tablespoons|"
    r"unit|units|iu|spray|sprays|patch|patches|ampoule|ampoules|vial|vials|"
    r"spoon|spoons)"
)

_NUMBER_WORDS_PATTERN = (
    "(?:"
    + "|".join(
        re.escape(word).replace(r"\ ", r"[\s\-]+")
        for word in sorted(_WORD_NUMBERS, key=len, reverse=True)
    )
    + ")"
)

_DOSAGE_RANGE_WORD_PATTERN = re.compile(
    rf"^\s*(?P<first>{_NUMBER_WORDS_PATTERN})\s+"
    rf"(?P<sep>to|or)\s+"
    rf"(?P<second>{_NUMBER_WORDS_PATTERN})\s+"
    rf"(?P<unit>{_DOSAGE_UNITS_PATTERN}\b)"
    rf"(?P<rest>.*)$",
    re.IGNORECASE,
)

_DOSAGE_SINGLE_WORD_PATTERN = re.compile(
    rf"^\s*(?P<count>{_NUMBER_WORDS_PATTERN})\s+"
    rf"(?P<unit>{_DOSAGE_UNITS_PATTERN}\b)"
    rf"(?P<rest>.*)$",
    re.IGNORECASE,
)

_DISCRETE_UNIT_PATTERN = re.compile(
    r"^\s*(?P<count>\d+(?:\.\d+)?|[a-z\-]+)\s+"
    r"(?:tablet|tablets|tab|tabs|capsule|capsules|cap|caps|pill|pills|"
    r"sachet|sachets|puff|puffs|drop|drops|lozenge|lozenges|suppository|suppositories)\b",
    re.IGNORECASE,
)

_AMBIGUOUS_FREQUENCY_TOKENS = (
    "as needed",
    "prn",
    "when required",
    "if needed",
    "as directed",
    "or",
    "to",
    "-",
)

_FREQUENCY_MAP: tuple[tuple[re.Pattern[str], int], ...] = (
    (re.compile(r"\b(four\s+times\s+(?:a\s+)?day|four\s+times\s+daily|4x\s*daily|qid|qds|every\s+6\s+hours?)\b", re.I), 4),
    (re.compile(r"\b(thrice\s+(?:a\s+)?day|thrice\s+daily|three\s+times\s+(?:a\s+)?day|three\s+times\s+daily|3x\s*daily|tid|tds|every\s+8\s+hours?)\b", re.I), 3),
    (re.compile(r"\b(twice\s+(?:a\s+)?day|twice\s+daily|two\s+times\s+(?:a\s+)?day|two\s+times\s+daily|2x\s*daily|bid|bd|every\s+12\s+hours?)\b", re.I), 2),
    (re.compile(r"\b(once\s+(?:a\s+)?day|once\s+daily|1x\s*daily|od|qd|every\s+24\s+hours?|daily)\b", re.I), 1),
)

_DURATION_PATTERN = re.compile(
    r"^\s*(?:for\s+)?(?P<num>\d+|[a-z\-]+(?:\s+[a-z]+)?)\s+(?P<unit>day|days|week|weeks)\s*$",
    re.IGNORECASE,
)


def _parse_number(token: str) -> int | float | None:
    cleaned = token.strip().lower()
    if cleaned in _WORD_NUMBERS:
        return _WORD_NUMBERS[cleaned]
    try:
        val = float(cleaned)
        return int(val) if val.is_integer() else val
    except ValueError:
        return None


def normalize_dosage(dosage: str | None) -> str | None:
    """Normalize unambiguous leading number words in dosage strings without altering meaning.

    Examples:
        "one tablet" -> "1 tablet"
        "two capsules" -> "2 capsules"
        "one to two tablets" -> "1 to 2 tablets"
        "half a tablet" -> "half a tablet" (unchanged)
        "take as directed" -> "take as directed" (unchanged)
    """
    if dosage is None:
        return None

    cleaned = " ".join(dosage.strip().split())
    if not cleaned:
        return None

    range_match = _DOSAGE_RANGE_WORD_PATTERN.match(cleaned)
    if range_match:
        first_num = _parse_number(range_match.group("first"))
        second_num = _parse_number(range_match.group("second"))
        if first_num is not None and second_num is not None:
            sep = range_match.group("sep").lower()
            unit = range_match.group("unit")
            rest = range_match.group("rest")
            return f"{first_num} {sep} {second_num} {unit}{rest}"

    single_match = _DOSAGE_SINGLE_WORD_PATTERN.match(cleaned)
    if single_match:
        count_num = _parse_number(single_match.group("count"))
        if count_num is not None:
            unit = single_match.group("unit")
            rest = single_match.group("rest")
            return f"{count_num} {unit}{rest}"

    return cleaned


def derive_unambiguous_quantity(
    dosage: str | None,
    frequency: str | None,
    duration: str | None,
) -> int | float | None:
    """Derive total dispensed quantity ONLY when dosage, frequency, and duration are unambiguous."""
    if not dosage or not frequency or not duration:
        return None

    dosage_match = _DISCRETE_UNIT_PATTERN.match(dosage)
    if not dosage_match:
        return None

    dose_count = _parse_number(dosage_match.group("count"))
    if dose_count is None or dose_count <= 0:
        return None

    freq_lower = frequency.lower()
    if any(tok in freq_lower for tok in _AMBIGUOUS_FREQUENCY_TOKENS):
        return None

    doses_per_day: int | None = None
    for pattern, count in _FREQUENCY_MAP:
        if pattern.search(frequency):
            doses_per_day = count
            break
    if doses_per_day is None:
        return None

    dur_match = _DURATION_PATTERN.match(duration)
    if not dur_match:
        return None

    dur_num = _parse_number(dur_match.group("num"))
    if dur_num is None or not isinstance(dur_num, int) or dur_num <= 0:
        return None

    unit = dur_match.group("unit").lower()
    days = dur_num * 7 if unit.startswith("week") else dur_num

    total = dose_count * doses_per_day * days
    if isinstance(total, float) and total.is_integer():
        return int(total)
    return total


class PrescriptionExtractor:
    """Transforms provider payloads into normalized, validated PrescriptionResult objects."""

    def __init__(
        self,
        *,
        normalizer: MedicineNormalizer | None = None,
        validator: PrescriptionValidator | None = None,
    ) -> None:
        self._normalizer = normalizer or MedicineNormalizer()
        self._validator = validator or PrescriptionValidator()

    def build_result(
        self,
        provider_response: ProviderExtractionResponse,
        *,
        input_type: str,
        audio: ValidatedAudioFile | None = None,
    ) -> PrescriptionResult:
        """Assemble, normalize, verify quantities, and validate a PrescriptionResult."""
        payload: GeminiExtractionPayload = provider_response.payload

        transcript = Transcript(
            text=payload.transcript_text.strip(),
            language=payload.language,
            is_audible=payload.is_audible,
            has_self_corrections=payload.has_self_corrections,
            correction_notes=list(payload.correction_notes),
            source="audio" if input_type == "audio" else "text",
        )

        medicines: list[Medicine] = []
        all_corrections: list[CorrectionRecord] = []

        for raw_med in payload.medicines:
            med = self._convert_medicine(raw_med)
            med = self._normalizer.normalize(med)
            med.missing_fields = self._compute_missing_fields(med)
            medicines.append(med)
            all_corrections.extend(med.corrections)

        prescription = Prescription(
            medicines=medicines,
            status="pending_doctor_review",
            general_instructions=payload.general_instructions,
            corrections=all_corrections,
        )

        metadata = ProcessingMetadata(
            provider=provider_response.provider,
            model=provider_response.model,
            input_type="audio" if input_type == "audio" else "text",
            audio_format=audio.extension if audio else None,
            audio_mime_type=audio.mime_type if audio else None,
            audio_bytes=audio.size_bytes if audio else None,
            upload_method=provider_response.upload_method,  # type: ignore[arg-type]
            request_count=provider_response.request_count,
            latency_ms=provider_response.latency_ms,
        )

        validation = self._validator.validate(prescription, strict=False)

        return PrescriptionResult(
            transcript=transcript,
            prescription=prescription,
            status="pending_doctor_review",
            processing_metadata=metadata,
            validation=validation,
        )

    def _convert_medicine(self, raw: GeminiExtractedMedicine) -> Medicine:
        uncertainties = [Uncertainty(**u.model_dump()) for u in raw.uncertainties]
        corrections = [CorrectionRecord(**c.model_dump()) for c in raw.corrections]

        quantity: int | float | None = raw.quantity
        quantity_status = raw.quantity_status

        if quantity is not None and isinstance(quantity, float) and quantity.is_integer():
            quantity = int(quantity)

        normalized_dosage = normalize_dosage(raw.dosage)

        if quantity_status == "explicit":
            if quantity is None or quantity <= 0:
                quantity = None
                quantity_status = "unknown"
        else:
            # Verify or derive deterministically so missing fields never produce guessed quantities.
            derived = derive_unambiguous_quantity(
                normalized_dosage, raw.frequency, raw.duration
            )
            if derived is not None:
                quantity = derived
                quantity_status = "derived"
            else:
                quantity = None
                quantity_status = "unknown"

        recognized = raw.recognized_name or raw.generic_name or raw.brand_name

        return Medicine(
            generic_name=raw.generic_name,
            brand_name=raw.brand_name,
            recognized_name=recognized,
            strength=raw.strength,
            dosage=normalized_dosage,
            frequency=raw.frequency,
            timing=raw.timing,
            duration=raw.duration,
            route=raw.route,
            quantity=quantity,
            quantity_status=quantity_status,
            additional_instructions=raw.additional_instructions,
            missing_fields=list(raw.missing_fields),
            uncertainties=uncertainties,
            corrections=corrections,
        )

    def _compute_missing_fields(self, med: Medicine) -> list[str]:
        return [
            field_name
            for field_name in CORE_PRESCRIPTION_FIELDS
            if not getattr(med, field_name)
        ]
