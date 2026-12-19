"""Validation logic for structured medical prescriptions."""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError as PydanticValidationError

from voiceify.exceptions import PrescriptionValidationError
from voiceify.schemas.prescription import (
    Prescription,
    PrescriptionResult,
    ValidationResult,
)

CORE_PRESCRIPTION_FIELDS = (
    "generic_name",
    "strength",
    "dosage",
    "frequency",
    "duration",
    "route",
)


class PrescriptionValidator:
    """Validates structural, quantity-consistency, and draft-status invariants.

    NOTE: Performs structural validation only — NOT clinical verification or review.
    """

    def validate(
        self,
        target: Prescription | PrescriptionResult | dict[str, Any],
        *,
        strict: bool = False,
    ) -> ValidationResult:
        """Validate a Prescription, PrescriptionResult, or raw dict.

        Args:
            target: The prescription object or dict to validate.
            strict: If True, raise PrescriptionValidationError when errors exist.

        Returns:
            ValidationResult summarizing errors, warnings, and missing fields.

        Raises:
            PrescriptionValidationError: If target cannot be parsed as a valid schema,
                or if `strict=True` and validation errors are present.
        """
        prescription = self._coerce_prescription(target)

        errors: list[str] = []
        warnings: list[str] = []
        missing_by_medicine: dict[int, list[str]] = {}
        uncertainties_count = 0

        if prescription.status != "pending_doctor_review":
            errors.append(
                f"Invalid prescription status {prescription.status!r}; "
                "must remain 'pending_doctor_review'."
            )

        if not prescription.medicines:
            errors.append("Prescription contains no extracted medicines.")

        for idx, med in enumerate(prescription.medicines):
            label = f"Medicine #{idx + 1}"

            if not (med.generic_name or med.brand_name or med.recognized_name):
                errors.append(
                    f"{label} has no identifiable generic_name, brand_name, or recognized_name."
                )

            # Quantity invariants
            if med.quantity is not None:
                if med.quantity <= 0:
                    errors.append(
                        f"{label} has non-positive quantity ({med.quantity})."
                    )
                if med.quantity_status == "unknown":
                    errors.append(
                        f"{label} has a numeric quantity ({med.quantity}) but quantity_status='unknown'."
                    )
            else:
                if med.quantity_status in ("explicit", "derived"):
                    errors.append(
                        f"{label} has quantity_status={med.quantity_status!r} but quantity is null."
                    )

            # Track missing core fields consistently
            computed_missing = [
                field_name
                for field_name in CORE_PRESCRIPTION_FIELDS
                if not getattr(med, field_name)
            ]
            # Union with any missing fields recorded on the medicine object
            combined_missing = list(
                dict.fromkeys([*computed_missing, *med.missing_fields])
            )
            if combined_missing:
                missing_by_medicine[idx] = combined_missing
                warnings.append(
                    f"{label} is missing field(s): {', '.join(combined_missing)}."
                )

            if med.uncertainties:
                uncertainties_count += len(med.uncertainties)
                for u in med.uncertainties:
                    warnings.append(
                        f"{label} uncertainty on '{u.field}': {u.reason}"
                    )

        is_valid = len(errors) == 0
        result = ValidationResult(
            is_valid=is_valid,
            requires_doctor_review=True,
            status="pending_doctor_review",
            errors=errors,
            warnings=warnings,
            missing_fields_by_medicine=missing_by_medicine,
            uncertainties_count=uncertainties_count,
        )

        if strict and not is_valid:
            raise PrescriptionValidationError(
                "Prescription validation failed: " + "; ".join(errors)
            )

        return result

    def _coerce_prescription(
        self, target: Prescription | PrescriptionResult | dict[str, Any]
    ) -> Prescription:
        if isinstance(target, PrescriptionResult):
            return target.prescription
        if isinstance(target, Prescription):
            return target
        if isinstance(target, dict):
            if "prescription" in target:
                try:
                    return PrescriptionResult.model_validate(target).prescription
                except PydanticValidationError as exc:
                    raise PrescriptionValidationError(
                        f"Invalid PrescriptionResult structure: {exc}"
                    ) from exc
            try:
                return Prescription.model_validate(target)
            except PydanticValidationError as exc:
                raise PrescriptionValidationError(
                    f"Invalid Prescription structure: {exc}"
                ) from exc

        raise PrescriptionValidationError(
            f"Unsupported type for prescription validation: {type(target).__name__}"
        )
