"""Tests for prescription validation rules and safety invariants."""

from __future__ import annotations

import pytest

from voiceify.exceptions import PrescriptionValidationError
from voiceify.schemas import Medicine, Prescription, Uncertainty
from voiceify.validation import PrescriptionValidator


def test_valid_prescription_passes_with_warnings_for_missing_optional_route() -> None:
    validator = PrescriptionValidator()
    prescription = Prescription(
        medicines=[
            Medicine(
                generic_name="Paracetamol",
                recognized_name="Paracetamol",
                strength="500 mg",
                dosage="1 tablet",
                frequency="twice daily",
                duration="5 days",
                route=None,
                quantity=10,
                quantity_status="derived",
                missing_fields=["route"],
            )
        ]
    )

    result = validator.validate(prescription)

    assert result.is_valid is True
    assert result.requires_doctor_review is True
    assert result.status == "pending_doctor_review"
    assert result.errors == []
    assert result.missing_fields_by_medicine == {0: ["route"]}
    assert len(result.warnings) == 1


def test_empty_medicines_fails_validation() -> None:
    validator = PrescriptionValidator()
    prescription = Prescription(medicines=[])

    result = validator.validate(prescription)
    assert result.is_valid is False
    assert "no extracted medicines" in result.errors[0].lower()

    with pytest.raises(PrescriptionValidationError):
        validator.validate(prescription, strict=True)


def test_quantity_status_mismatch_raises_validation_error() -> None:
    validator = PrescriptionValidator()
    prescription = Prescription(
        medicines=[
            Medicine(
                generic_name="Ibuprofen",
                recognized_name="Ibuprofen",
                quantity=10,
                quantity_status="unknown",
            )
        ]
    )

    result = validator.validate(prescription)
    assert result.is_valid is False
    assert any("quantity_status='unknown'" in err for err in result.errors)


def test_uncertainties_are_counted_and_surfaced_as_warnings() -> None:
    validator = PrescriptionValidator()
    prescription = Prescription(
        medicines=[
            Medicine(
                generic_name=None,
                recognized_name="Cef...",
                uncertainties=[
                    Uncertainty(
                        field="generic_name",
                        reason="Ambiguous antibiotic name.",
                    )
                ],
            )
        ]
    )

    result = validator.validate(prescription)
    assert result.is_valid is True
    assert result.uncertainties_count == 1
    assert any("uncertainty on 'generic_name'" in w for w in result.warnings)
