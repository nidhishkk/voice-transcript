"""Medicine name standardization and safety-focused matching."""

from __future__ import annotations

import difflib
import re
from collections.abc import Iterable

from voiceify.medicines.database import SAMPLE_MEDICINE_DATABASE, MedicineEntry
from voiceify.schemas.prescription import Medicine, Uncertainty


def _norm_key(value: str) -> str:
    """Normalize a medicine string for lookup comparisons."""
    cleaned = re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()
    return cleaned


class MedicineNormalizer:
    """Normalizes medicine names against a reference database without unsafe substitution."""

    def __init__(
        self,
        entries: Iterable[MedicineEntry] = SAMPLE_MEDICINE_DATABASE,
        *,
        fuzzy_threshold: float = 0.70,
    ) -> None:
        self._entries = tuple(entries)
        self._fuzzy_threshold = fuzzy_threshold

        self._generic_index: dict[str, MedicineEntry] = {}
        self._brand_index: dict[str, tuple[MedicineEntry, str]] = {}
        self._alias_index: dict[str, MedicineEntry] = {}
        self._all_names: list[tuple[str, MedicineEntry]] = []

        for entry in self._entries:
            g_key = _norm_key(entry.generic_name)
            self._generic_index[g_key] = entry
            self._all_names.append((g_key, entry))

            for brand in entry.brand_names:
                b_key = _norm_key(brand)
                self._brand_index[b_key] = (entry, brand)
                self._all_names.append((b_key, entry))

            for alias in (*entry.aliases, *entry.asr_variations):
                a_key = _norm_key(alias)
                self._alias_index[a_key] = entry
                self._all_names.append((a_key, entry))

    def normalize(self, medicine: Medicine) -> Medicine:
        """Standardize medicine fields while preserving original wording and ambiguity."""
        updated = medicine.model_copy(deep=True)
        raw_name = updated.recognized_name or updated.generic_name or updated.brand_name
        if not updated.recognized_name and raw_name:
            updated.recognized_name = raw_name

        if not raw_name or not raw_name.strip():
            updated.normalization_status = "unmatched"
            updated.normalization_notes = "No medicine name was available to normalize."
            return updated

        # If Gemini already flagged a name uncertainty, do not silently resolve it.
        has_existing_name_uncertainty = any(
            u.field in {"generic_name", "brand_name", "medicine_name", "recognized_name"}
            for u in updated.uncertainties
        )

        # Prefer checking generic_name first if present, else recognized_name, else brand_name.
        lookup_candidates = [
            item for item in (updated.generic_name, updated.recognized_name, updated.brand_name)
            if item and item.strip()
        ]

        if has_existing_name_uncertainty:
            updated.normalization_status = "fuzzy_uncertain"
            updated.normalization_notes = (
                "Preserved original recognized wording because extraction flagged "
                "medicine-name uncertainty; automatic substitution disabled."
            )
            return updated

        for candidate in lookup_candidates:
            key = _norm_key(candidate)
            if not key:
                continue

            if key in self._generic_index:
                entry = self._generic_index[key]
                updated.generic_name = entry.generic_name
                updated.normalization_status = "matched_generic"
                updated.normalization_notes = (
                    f"Matched generic medicine '{entry.generic_name}'."
                )
                self._standardize_brand_if_matching(updated, entry)
                return updated

            if key in self._brand_index:
                entry, canonical_brand = self._brand_index[key]
                updated.brand_name = canonical_brand
                if not updated.generic_name:
                    updated.generic_name = entry.generic_name
                elif _norm_key(updated.generic_name) != _norm_key(entry.generic_name):
                    updated.uncertainties.append(
                        Uncertainty(
                            field="generic_name",
                            reason=(
                                f"Recognized brand '{canonical_brand}' maps to "
                                f"'{entry.generic_name}' in the sample database, which "
                                f"differs from extracted generic '{updated.generic_name}'."
                            ),
                            original_text=updated.recognized_name,
                            candidates=[entry.generic_name, updated.generic_name],
                        )
                    )
                    updated.normalization_status = "fuzzy_uncertain"
                    updated.normalization_notes = (
                        "Conflicting brand and generic mapping flagged for doctor review."
                    )
                    return updated

                updated.normalization_status = "matched_brand"
                updated.normalization_notes = (
                    f"Matched brand '{canonical_brand}' to generic '{entry.generic_name}'."
                )
                return updated

            if key in self._alias_index:
                entry = self._alias_index[key]
                updated.generic_name = entry.generic_name
                updated.normalization_status = "matched_alias"
                updated.normalization_notes = (
                    f"Standardized alias/speech variation '{candidate}' to "
                    f"'{entry.generic_name}' while preserving recognized_name."
                )
                self._standardize_brand_if_matching(updated, entry)
                return updated

        # No exact match: check for near matches WITHOUT auto-substituting.
        primary_key = _norm_key(raw_name)
        fuzzy_candidates = self._find_fuzzy_candidates(primary_key)
        if fuzzy_candidates:
            updated.normalization_status = "fuzzy_uncertain"
            updated.normalization_notes = (
                f"No exact match for '{raw_name}'; flagged similar candidates "
                f"for doctor review without substituting."
            )
            updated.uncertainties.append(
                Uncertainty(
                    field="generic_name",
                    reason=(
                        f"Medicine name '{raw_name}' did not match an exact entry in the "
                        "sample database; similar medicine names found and require "
                        "doctor confirmation."
                    ),
                    original_text=raw_name,
                    candidates=fuzzy_candidates,
                )
            )
            return updated

        updated.normalization_status = "unmatched"
        updated.normalization_notes = (
            f"'{raw_name}' was not found in the sample local reference database; "
            "original wording preserved."
        )
        return updated

    def _standardize_brand_if_matching(
        self, medicine: Medicine, entry: MedicineEntry
    ) -> None:
        if not medicine.brand_name:
            return
        b_key = _norm_key(medicine.brand_name)
        if b_key in self._brand_index:
            matched_entry, canonical_brand = self._brand_index[b_key]
            if matched_entry.generic_name == entry.generic_name:
                medicine.brand_name = canonical_brand

    def _find_fuzzy_candidates(self, query_key: str) -> list[str]:
        scored: dict[str, float] = {}
        for known_key, entry in self._all_names:
            ratio = difflib.SequenceMatcher(None, query_key, known_key).ratio()
            if ratio >= self._fuzzy_threshold:
                best = scored.get(entry.generic_name, 0.0)
                if ratio > best:
                    scored[entry.generic_name] = ratio
        ordered = sorted(scored.items(), key=lambda item: item[1], reverse=True)
        return [name for name, _ in ordered[:3]]
