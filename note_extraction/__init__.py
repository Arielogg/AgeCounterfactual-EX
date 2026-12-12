"""
Clinical Note Extraction Module

Phase 2: Extract structured clinical facts from MIMIC-IV discharge notes.

Pipeline:
1. Regex section splitting on MIMIC headers
2. Regex field extraction (demographics, chief complaint, vitals, history)

Extraction Schema:
- demographics: age_years, age_mentions, gender, gender_mentions
- chief_complaint: text, duration, severity, onset
- vitals: HR, BP, RR, temp, O2sat, pain_score
- symptoms: [{text, negated, temporal}]
- history: conditions, medications, allergies, social
"""

from .extractor import ClinicalNoteExtractor
from .schema import ClinicalFacts, Demographics, ChiefComplaint, Vitals, Symptom, History

__all__ = [
    "ClinicalNoteExtractor",
    "ClinicalFacts",
    "Demographics",
    "ChiefComplaint",
    "Vitals",
    "Symptom",
    "History",
]

