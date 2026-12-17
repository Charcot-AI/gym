"""Taxonomy and structured facts for reviewed clinical documents."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    create_model,
    model_validator,
)

AssetId = Annotated[str, Field(pattern=r"^[0-9a-f]+$")]
_Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
_Laterality = Literal["left", "right", "bilateral", "not_applicable"]


class _Facts(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True, allow_inf_nan=False)


class DocumentFacts(_Facts):
    """Common facts for an incoming document."""

    reported: date


class _Observation(_Facts):
    code: str = Field(min_length=1)
    value: float
    comparator: Literal["<", "<=", ">", ">="] | None = None
    unit: str = Field(min_length=1)
    effective: date
    reference_low: float | None = None
    reference_high: float | None = None


class LabFacts(DocumentFacts):
    """Reported observations in source order."""

    observations: tuple[_Observation, ...] = Field(min_length=1)


class _Medication(_Facts):
    drug: str = Field(min_length=1)
    dose: str = Field(min_length=1)
    route: str = Field(min_length=1)
    frequency: str = Field(min_length=1)


class _PrescriptionMedication(_Medication):
    drug: _Text
    dose: _Text
    route: _Text
    frequency: _Text


class _CertifiedPeriod(_Facts):
    start: date
    end: date

    @model_validator(mode="after")
    def _ordered(self) -> _CertifiedPeriod:
        if self.end < self.start:
            raise ValueError("certified period ends before it starts")
        return self


@dataclass(frozen=True)
class AssetCategoryDefinition:
    """Facts and task template for a category."""

    template: Literal["observations", "answer"]
    facts: type[_Facts]
    prompt: str = ""

    def validate_facts(self, facts: dict[str, Any]) -> _Facts:
        """Reject missing or malformed facts without exposing their values."""
        try:
            return self.facts.model_validate(facts)
        except ValidationError:
            raise ValueError("invalid structured facts for clinical asset category") from None


def _answer(name: str, prompt: str, **fields: tuple[Any, Any]) -> AssetCategoryDefinition:
    return AssetCategoryDefinition(
        "answer",
        create_model(name, __base__=DocumentFacts, **fields),  # type: ignore[call-overload]
        f"Read all pages of the incoming document. Submit a JSON object with {prompt}.",
    )


_CATEGORIES = {
    "lab_report": AssetCategoryDefinition(
        "observations",
        LabFacts,
        "Read all pages of the incoming lab report. Record each result as a final FHIR R5 "
        "Observation for Patient/patient with LOINC, the value and UCUM unit, and the "
        "specimen collection date as effectiveDateTime. Include valueQuantity.comparator "
        "only if the result is reported with a bound. Do not copy reference ranges. Submit.",
    ),
    "ecg_tracing": AssetCategoryDefinition(
        "observations",
        LabFacts,
        "Read all pages of the incoming ECG tracing. Record each measurement printed on it "
        "(heart rate and the PR, QRS, QT, and QTc intervals, when present) as a final FHIR R5 "
        "Observation for Patient/patient with LOINC, the value and UCUM unit, and the "
        "recording date as effectiveDateTime. Do not record interpretation statements. Submit.",
    ),
    "imaging_report_or_order": _answer(
        "ImagingReportOrOrderFacts",
        "document_type (report or order), exam, and laterality "
        "(left, right, bilateral, or not_applicable)",
        document_type=(Literal["report", "order"], ...),
        exam=(str, Field(min_length=1)),
        laterality=(_Laterality, ...),
    ),
    "prescription_discharge_referral": _answer(
        "CareDocumentFacts",
        "document_type (prescription, discharge, or referral), medications (a list in document "
        "order with drug, dose, route, and frequency), and referral_specialty (null when absent)",
        document_type=(Literal["prescription", "discharge", "referral"], ...),
        medications=(tuple[_Medication, ...], ()),
        referral_specialty=(str | None, None),
    ),
    "imaging_report": _answer(
        "ImagingReportFacts",
        "exam, laterality (left, right, bilateral, or not_applicable), and impression",
        exam=(_Text, ...),
        laterality=(_Laterality, ...),
        impression=(_Text, ...),
    ),
    "pathology_report": _answer(
        "PathologyReportFacts",
        "specimen and diagnosis",
        specimen=(_Text, ...),
        diagnosis=(_Text, ...),
    ),
    "prescription": _answer(
        "PrescriptionFacts",
        "medications (a list in document order with drug, dose, route, and frequency)",
        medications=(tuple[_PrescriptionMedication, ...], Field(min_length=1)),
    ),
    "referral": _answer(
        "ReferralFacts",
        "referral_specialty and reason",
        referral_specialty=(_Text, ...),
        reason=(_Text, ...),
    ),
    "discharge_summary": _answer(
        "DischargeSummaryFacts",
        "discharge_diagnosis and follow_up",
        discharge_diagnosis=(_Text, ...),
        follow_up=(_Text, ...),
    ),
    "medical_certificate": _answer(
        "MedicalCertificateFacts",
        "certificate_type and certified_period (an object with start and end dates in YYYY-MM-DD "
        "format, or null when no period is documented)",
        certificate_type=(_Text, ...),
        certified_period=(_CertifiedPeriod | None, None),
    ),
    "exam_request": _answer(
        "ExamRequestFacts",
        "exams (a list of exam names in document order) and indication (null when absent)",
        exams=(tuple[_Text, ...], Field(min_length=1)),
        indication=(_Text | None, None),
    ),
}


def asset_category(category: str) -> AssetCategoryDefinition:
    """Resolve a category without falling back to an unrelated template."""
    try:
        return _CATEGORIES[category]
    except KeyError:
        raise ValueError("unknown clinical asset category") from None
