"""Gemini-powered medicine verification service grounded in supplied reference data.

NOTE: Prescription-drafting support layer only, NOT a clinical decision-making system.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Iterable
from typing import Any

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from voiceify.config import VoiceifyConfig
from voiceify.medicines.database import SAMPLE_MEDICINE_DATABASE, MedicineEntry
from voiceify.medicines.normalizer import _norm_key
from voiceify.providers.gemini import (
    call_with_retry,
    create_gemini_client,
    parse_structured_response,
)
from voiceify.schemas.prescription import (
    Medicine,
    MedicineVerification,
    Prescription,
    PrescriptionResult,
    Uncertainty,
    VerificationResult,
    VerificationStatus,
)

VERIFICATION_SYSTEM_INSTRUCTION = (
    "You are a prescription-drafting verification assistant. Compare extracted medicine "
    "entries ONLY against the supplied trusted reference records and flag inconsistencies, "
    "missing details, or unverified strengths for doctor review. You are NOT a clinical "
    "decision-making system. Never invent authoritative medicine strengths, dosages, or "
    "routes. Never approve, prescribe, correct, or substitute any medicine. If absent from "
    "reference data, set status='not_found_in_reference'. If reference strengths are "
    "unavailable or do not match, set 'needs_verification' or 'ambiguous'."
)


class _GeminiVerificationUncertainty(BaseModel):
    field: str
    reason: str
    original_text: str | None = None
    candidates: list[str] = Field(default_factory=list)


class _GeminiMedicineVerificationItem(BaseModel):
    medicine_index: int
    status: VerificationStatus
    name_consistent: bool | None = None
    strength_matches_reference: bool | None = None
    dosage_frequency_consistent: bool | None = None
    warnings: list[str] = Field(default_factory=list)
    uncertainties: list[_GeminiVerificationUncertainty] = Field(default_factory=list)
    notes: str | None = None


class GeminiVerificationPayload(BaseModel):
    """Structured JSON payload returned by Gemini during medicine verification."""

    items: list[_GeminiMedicineVerificationItem] = Field(default_factory=list)
    overall_notes: str | None = None


def _norm_strength(value: str) -> str:
    return re.sub(r"\s+", "", value.strip().lower())


def _find_reference_entry(medicine: Medicine, entries: tuple[MedicineEntry, ...]) -> MedicineEntry | None:
    for candidate in (medicine.generic_name, medicine.brand_name, medicine.recognized_name):
        key = _norm_key(candidate) if candidate and candidate.strip() else ""
        if not key:
            continue
        for entry in entries:
            known = (entry.generic_name, *entry.brand_names, *entry.aliases, *entry.asr_variations)
            if any(_norm_key(k) == key for k in known):
                return entry
    return None


def _aggregate_status(statuses: list[VerificationStatus]) -> VerificationStatus:
    for priority in ("ambiguous", "needs_verification", "not_found_in_reference", "verified_against_reference"):
        if priority in statuses:
            return priority
    return "not_assessed"


def _build_verification_prompt(medicines_context: list[dict[str, Any]]) -> str:
    return (
        "Verify each extracted medicine entry ONLY against its paired `reference_entry`.\n"
        "- If `reference_entry` is null: status='not_found_in_reference', strength_matches_reference=null.\n"
        "- If `reference_entry.common_strengths` is empty or extracted `strength` is missing: "
        "strength_matches_reference=null, status='needs_verification' or 'ambiguous'.\n"
        "- If extracted `strength` does not match `reference_entry.common_strengths`: "
        "strength_matches_reference=false, status='needs_verification', add warning & uncertainty.\n"
        "- Only return 'verified_against_reference' when name, strength, and dosage/frequency match "
        "with no unresolved ambiguities.\n\n"
        f"```json\n{json.dumps(medicines_context, indent=2)}\n```"
    )


class MedicineVerifier:
    """Separate Gemini-powered verification layer comparing extracted medicines to reference data."""

    def __init__(
        self,
        config: VoiceifyConfig,
        *,
        client: genai.Client | None = None,
        reference_entries: Iterable[MedicineEntry] = SAMPLE_MEDICINE_DATABASE,
    ) -> None:
        self._config = config
        self._secrets: tuple[str | None, ...] = (config.api_key,)
        self._default_reference_entries = tuple(reference_entries)
        self._client = client if client is not None else create_gemini_client(config, secrets=self._secrets)

    def verify(
        self,
        prescription: Prescription,
        *,
        reference_entries: Iterable[MedicineEntry] | None = None,
    ) -> VerificationResult:
        """Verify extracted medicines against supplied reference data without mutating them."""
        if not prescription.medicines:
            return VerificationResult(
                overall_status="not_assessed",
                warnings=["No medicines available to verify."],
                provider=self._config.provider,
                model=self._config.model,
                latency_ms=0.0,
            )

        entries = tuple(reference_entries) if reference_entries is not None else self._default_reference_entries
        matched_entries: dict[int, MedicineEntry | None] = {}
        context_items: list[dict[str, Any]] = []
        for idx, med in enumerate(prescription.medicines):
            ref = _find_reference_entry(med, entries)
            matched_entries[idx] = ref
            context_items.append({
                "medicine_index": idx,
                "extracted": {
                    "generic_name": med.generic_name,
                    "brand_name": med.brand_name,
                    "recognized_name": med.recognized_name,
                    "strength": med.strength,
                    "dosage": med.dosage,
                    "frequency": med.frequency,
                    "timing": med.timing,
                    "duration": med.duration,
                    "route": med.route,
                    "missing_fields": list(med.missing_fields),
                    "existing_uncertainties": [u.model_dump() for u in med.uncertainties],
                },
                "reference_entry": (
                    {
                        "generic_name": ref.generic_name,
                        "brand_names": list(ref.brand_names),
                        "aliases": list(ref.aliases),
                        "common_strengths": list(ref.common_strengths),
                    }
                    if ref is not None
                    else None
                ),
            })

        start_time = time.perf_counter()
        gen_config = types.GenerateContentConfig(
            system_instruction=VERIFICATION_SYSTEM_INSTRUCTION,
            response_mime_type="application/json",
            response_schema=GeminiVerificationPayload,
            temperature=self._config.temperature,
        )
        response = call_with_retry(
            lambda: self._client.models.generate_content(
                model=self._config.model,
                contents=_build_verification_prompt(context_items),
                config=gen_config,
            ),
            self._config,
            operation="medicine verification",
            secrets=self._secrets,
        )
        payload: GeminiVerificationPayload = parse_structured_response(
            response,
            GeminiVerificationPayload,
            operation="medicine verification",
            secrets=self._secrets,
        )
        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

        items_by_index = {item.medicine_index: item for item in payload.items}
        verifications = [
            self._apply_reference_guardrails(idx, med, matched_entries[idx], items_by_index.get(idx))
            for idx, med in enumerate(prescription.medicines)
        ]
        return VerificationResult(
            overall_status=_aggregate_status([v.status for v in verifications]),
            medicine_verifications=verifications,
            warnings=[w for v in verifications for w in v.warnings],
            uncertainties=[u for v in verifications for u in v.uncertainties],
            provider=self._config.provider,
            model=self._config.model,
            latency_ms=latency_ms,
        )

    def verify_result(
        self,
        result: PrescriptionResult,
        *,
        reference_entries: Iterable[MedicineEntry] | None = None,
    ) -> PrescriptionResult:
        """Return a deep copy of PrescriptionResult enriched with verification output."""
        updated = result.model_copy(deep=True)
        verification = self.verify(updated.prescription, reference_entries=reference_entries)
        updated.verification = verification
        updated.status = "pending_doctor_review"
        updated.prescription.status = "pending_doctor_review"

        if updated.validation is not None:
            updated.validation.warnings = list(dict.fromkeys([*updated.validation.warnings, *verification.warnings]))
            updated.validation.uncertainties_count += len(verification.uncertainties)
            updated.validation.requires_doctor_review = True
            updated.validation.status = "pending_doctor_review"
        return updated

    def _apply_reference_guardrails(
        self,
        index: int,
        medicine: Medicine,
        reference: MedicineEntry | None,
        raw_item: _GeminiMedicineVerificationItem | None,
    ) -> MedicineVerification:
        """Enforce deterministic safety checks so Gemini cannot invent reference verification."""
        warnings = list(raw_item.warnings) if raw_item else []
        uncertainties = [Uncertainty(**u.model_dump()) for u in raw_item.uncertainties] if raw_item else []
        status: VerificationStatus = raw_item.status if raw_item else "not_assessed"
        name_consistent = raw_item.name_consistent if raw_item else None
        strength_matches = raw_item.strength_matches_reference if raw_item else None
        dosage_freq_consistent = raw_item.dosage_frequency_consistent if raw_item else None
        notes = raw_item.notes if raw_item else None
        ref_strengths = list(reference.common_strengths) if reference else []

        if reference is None:
            label = medicine.recognized_name or medicine.generic_name or medicine.brand_name or f"Medicine #{index + 1}"
            msg = f"'{label}' was not found in the supplied reference database; strength and identity remain unverified."
            if not any("not found" in w.lower() or "absent" in w.lower() for w in warnings):
                warnings.append(msg)
            if not any(u.field in {"generic_name", "strength"} for u in uncertainties):
                uncertainties.append(Uncertainty(field="generic_name", reason=msg, original_text=medicine.recognized_name))
            return MedicineVerification(
                medicine_index=index,
                status="not_found_in_reference",
                dosage_frequency_consistent=dosage_freq_consistent,
                warnings=warnings,
                uncertainties=uncertainties,
                notes=notes,
            )

        has_ambiguity = any(
            u.field in {"generic_name", "brand_name", "medicine_name", "recognized_name", "strength"}
            for u in medicine.uncertainties
        )
        if has_ambiguity and status == "verified_against_reference":
            status = "ambiguous"

        if not ref_strengths:
            strength_matches = None
            if status == "verified_against_reference":
                status = "needs_verification"
            msg = f"No reference strengths were supplied for '{reference.generic_name}'; strength cannot be verified."
            if not any("reference strength" in w.lower() or "no reference" in w.lower() for w in warnings):
                warnings.append(msg)
        elif not medicine.strength or not medicine.strength.strip():
            strength_matches = None
            if status == "verified_against_reference":
                status = "needs_verification"
            if not any("strength" in w.lower() for w in warnings):
                warnings.append(f"Extracted strength is missing for '{reference.generic_name}'.")
        elif _norm_strength(medicine.strength) not in {_norm_strength(s) for s in ref_strengths}:
            strength_matches = False
            if status in {"verified_against_reference", "not_assessed", "not_found_in_reference"}:
                status = "needs_verification"
            msg = (
                f"Extracted strength '{medicine.strength}' for '{reference.generic_name}' "
                f"does not match supplied reference strengths {ref_strengths}."
            )
            if not any(medicine.strength.lower() in w.lower() for w in warnings):
                warnings.append(msg)
            if not any(u.field == "strength" for u in uncertainties):
                uncertainties.append(
                    Uncertainty(field="strength", reason=msg, original_text=medicine.strength, candidates=ref_strengths)
                )
        else:
            strength_matches = True

        if raw_item is None and status == "not_assessed":
            warnings.append(f"Verification response omitted Medicine #{index + 1}; marked 'not_assessed'.")

        return MedicineVerification(
            medicine_index=index,
            status=status,
            name_consistent=name_consistent,
            strength_matches_reference=strength_matches,
            dosage_frequency_consistent=dosage_freq_consistent,
            reference_strengths=ref_strengths,
            warnings=warnings,
            uncertainties=uncertainties,
            notes=notes,
        )
