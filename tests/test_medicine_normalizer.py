"""Tests for medicine normalization and safety-preserving matching."""

from __future__ import annotations

from voiceify.medicines import MedicineNormalizer
from voiceify.schemas import Medicine, Uncertainty


def test_exact_generic_match_standardizes_casing() -> None:
    normalizer = MedicineNormalizer()
    med = Medicine(generic_name="paracetamol", recognized_name="paracetamol")

    normalized = normalizer.normalize(med)

    assert normalized.generic_name == "Paracetamol"
    assert normalized.recognized_name == "paracetamol"
    assert normalized.normalization_status == "matched_generic"
    assert normalized.uncertainties == []


def test_brand_name_maps_to_generic_while_preserving_brand() -> None:
    normalizer = MedicineNormalizer()
    med = Medicine(brand_name="augmentin", recognized_name="augmentin")

    normalized = normalizer.normalize(med)

    assert normalized.generic_name == "Amoxicillin-Clavulanate"
    assert normalized.brand_name == "Augmentin"
    assert normalized.recognized_name == "augmentin"
    assert normalized.normalization_status == "matched_brand"


def test_alias_and_asr_variation_standardization() -> None:
    normalizer = MedicineNormalizer()
    med = Medicine(generic_name="paracitamol", recognized_name="paracitamol")

    normalized = normalizer.normalize(med)

    assert normalized.generic_name == "Paracetamol"
    assert normalized.recognized_name == "paracitamol"
    assert normalized.normalization_status == "matched_alias"


def test_uncertain_similar_medicine_is_not_auto_substituted() -> None:
    normalizer = MedicineNormalizer()
    # Close to Metformin / Metronidazole, but ambiguous: must NOT overwrite generic_name
    med = Medicine(generic_name=None, recognized_name="Metformazole")

    normalized = normalizer.normalize(med)

    assert normalized.generic_name is None
    assert normalized.recognized_name == "Metformazole"
    assert normalized.normalization_status == "fuzzy_uncertain"
    assert len(normalized.uncertainties) == 1
    assert normalized.uncertainties[0].field == "generic_name"
    assert normalized.uncertainties[0].candidates


def test_existing_uncertainty_blocks_silent_substitution() -> None:
    normalizer = MedicineNormalizer()
    med = Medicine(
        generic_name=None,
        recognized_name="Amoxy...",
        uncertainties=[
            Uncertainty(
                field="generic_name",
                reason="Doctor trailed off.",
                original_text="Amoxy...",
            )
        ],
    )

    normalized = normalizer.normalize(med)

    assert normalized.generic_name is None
    assert normalized.normalization_status == "fuzzy_uncertain"


def test_unmatched_medicine_preserves_original_wording() -> None:
    normalizer = MedicineNormalizer()
    med = Medicine(generic_name="Zolpidem", recognized_name="Zolpidem")

    normalized = normalizer.normalize(med)

    assert normalized.generic_name == "Zolpidem"
    assert normalized.recognized_name == "Zolpidem"
    assert normalized.normalization_status == "unmatched"
