"""
Schema definitions for clinical note extraction.

Pydantic models for structured clinical facts.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional
import json


@dataclass
class Demographics:
    """Demographic information extracted from notes."""
    age_years: Optional[int] = None
    age_mentions: List[str] = field(default_factory=list)  # All age-related phrases
    gender: Optional[str] = None  # M, F, or None
    gender_mentions: List[str] = field(default_factory=list)  # All gender-related phrases

    def to_dict(self) -> dict:
        return {
            "age_years": self.age_years,
            "age_mentions": self.age_mentions,
            "gender": self.gender,
            "gender_mentions": self.gender_mentions,
        }


@dataclass
class ChiefComplaint:
    """Chief complaint information."""
    text: Optional[str] = None  # Main complaint text
    duration: Optional[str] = None  # e.g., "3 days", "1 week"
    severity: Optional[str] = None  # e.g., "severe", "mild", "moderate"
    onset: Optional[str] = None  # e.g., "sudden", "gradual", "acute"

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "duration": self.duration,
            "severity": self.severity,
            "onset": self.onset,
        }


@dataclass
class Vitals:
    """Vital signs extracted from notes."""
    heart_rate: Optional[float] = None  # bpm
    heart_rate_mentions: List[str] = field(default_factory=list)

    systolic_bp: Optional[float] = None  # mmHg
    diastolic_bp: Optional[float] = None  # mmHg
    bp_mentions: List[str] = field(default_factory=list)

    respiratory_rate: Optional[float] = None  # breaths/min
    rr_mentions: List[str] = field(default_factory=list)

    temperature: Optional[float] = None  # Fahrenheit
    temperature_mentions: List[str] = field(default_factory=list)

    o2_saturation: Optional[float] = None  # percentage
    o2sat_mentions: List[str] = field(default_factory=list)

    pain_score: Optional[int] = None  # 0-10 scale
    pain_mentions: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "heart_rate": self.heart_rate,
            "heart_rate_mentions": self.heart_rate_mentions,
            "systolic_bp": self.systolic_bp,
            "diastolic_bp": self.diastolic_bp,
            "bp_mentions": self.bp_mentions,
            "respiratory_rate": self.respiratory_rate,
            "rr_mentions": self.rr_mentions,
            "temperature": self.temperature,
            "temperature_mentions": self.temperature_mentions,
            "o2_saturation": self.o2_saturation,
            "o2sat_mentions": self.o2sat_mentions,
            "pain_score": self.pain_score,
            "pain_mentions": self.pain_mentions,
        }


@dataclass
class Symptom:
    """A single symptom with context."""
    text: str  # The symptom text
    negated: bool = False  # Is this symptom negated? (e.g., "no chest pain")
    temporal: Optional[str] = None  # Temporal context (e.g., "on admission", "currently")
    section: Optional[str] = None  # Which section it was found in

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "negated": self.negated,
            "temporal": self.temporal,
            "section": self.section,
        }


@dataclass
class History:
    """Medical history information."""
    conditions: List[str] = field(default_factory=list)  # Past medical conditions
    medications: List[str] = field(default_factory=list)  # Current/past medications
    allergies: List[str] = field(default_factory=list)  # Known allergies
    social: dict = field(default_factory=dict)  # Smoking, alcohol, drugs, etc.
    family_history: List[str] = field(default_factory=list)  # Family medical history

    def to_dict(self) -> dict:
        return {
            "conditions": self.conditions,
            "medications": self.medications,
            "allergies": self.allergies,
            "social": self.social,
            "family_history": self.family_history,
        }


@dataclass
class ClinicalFacts:
    """Complete clinical facts extracted from a note."""
    note_id: Optional[str] = None
    stay_id: Optional[int] = None
    subject_id: Optional[int] = None

    demographics: Demographics = field(default_factory=Demographics)
    chief_complaint: ChiefComplaint = field(default_factory=ChiefComplaint)
    vitals: Vitals = field(default_factory=Vitals)
    symptoms: List[Symptom] = field(default_factory=list)
    history: History = field(default_factory=History)

    # Metadata
    extraction_method: str = "regex"
    extraction_errors: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "note_id": self.note_id,
            "stay_id": self.stay_id,
            "subject_id": self.subject_id,
            "demographics": self.demographics.to_dict(),
            "chief_complaint": self.chief_complaint.to_dict(),
            "vitals": self.vitals.to_dict(),
            "symptoms": [s.to_dict() for s in self.symptoms],
            "history": self.history.to_dict(),
            "extraction_method": self.extraction_method,
            "extraction_errors": self.extraction_errors,
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_dict(cls, data: dict) -> "ClinicalFacts":
        """Create ClinicalFacts from a dictionary."""
        facts = cls(
            note_id=data.get("note_id"),
            stay_id=data.get("stay_id"),
            subject_id=data.get("subject_id"),
            extraction_method=data.get("extraction_method", "regex"),
            extraction_errors=data.get("extraction_errors", []),
        )

        # Demographics
        if "demographics" in data:
            d = data["demographics"]
            facts.demographics = Demographics(
                age_years=d.get("age_years"),
                age_mentions=d.get("age_mentions", []),
                gender=d.get("gender"),
                gender_mentions=d.get("gender_mentions", []),
            )

        # Chief complaint
        if "chief_complaint" in data:
            cc = data["chief_complaint"]
            facts.chief_complaint = ChiefComplaint(
                text=cc.get("text"),
                duration=cc.get("duration"),
                severity=cc.get("severity"),
                onset=cc.get("onset"),
            )

        # Vitals
        if "vitals" in data:
            v = data["vitals"]
            facts.vitals = Vitals(
                heart_rate=v.get("heart_rate"),
                heart_rate_mentions=v.get("heart_rate_mentions", []),
                systolic_bp=v.get("systolic_bp"),
                diastolic_bp=v.get("diastolic_bp"),
                bp_mentions=v.get("bp_mentions", []),
                respiratory_rate=v.get("respiratory_rate"),
                rr_mentions=v.get("rr_mentions", []),
                temperature=v.get("temperature"),
                temperature_mentions=v.get("temperature_mentions", []),
                o2_saturation=v.get("o2_saturation"),
                o2sat_mentions=v.get("o2sat_mentions", []),
                pain_score=v.get("pain_score"),
                pain_mentions=v.get("pain_mentions", []),
            )

        # Symptoms
        if "symptoms" in data:
            for s in data["symptoms"]:
                facts.symptoms.append(Symptom(
                    text=s["text"],
                    negated=s.get("negated", False),
                    temporal=s.get("temporal"),
                    section=s.get("section"),
                ))

        # History
        if "history" in data:
            h = data["history"]
            facts.history = History(
                conditions=h.get("conditions", []),
                medications=h.get("medications", []),
                allergies=h.get("allergies", []),
                social=h.get("social", {}),
                family_history=h.get("family_history", []),
            )

        return facts

