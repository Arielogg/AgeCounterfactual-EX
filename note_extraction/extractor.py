"""
Clinical note extraction from MIMIC-IV discharge summaries.

Two-tier extraction:
  1. Section splitting (regex on MIMIC headers)
  2. Field extraction (regex for demographics, CC, vitals, history)
"""
from __future__ import annotations

import logging
import re
from typing import Dict, List, Optional, Tuple

from .schema import (
    ChiefComplaint,
    ClinicalFacts,
    Demographics,
    History,
    Vitals,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Section header patterns (order matters: first match wins)
# ---------------------------------------------------------------------------
# Each tuple: (canonical_name, regex pattern)
_SECTION_PATTERNS: List[Tuple[str, re.Pattern]] = [
    ("chief_complaint", re.compile(
        r"^(?:Chief Complaint|CHIEF COMPLAINT)[:\s]*$", re.M | re.I)),
    ("hpi", re.compile(
        r"^(?:History of Present Illness|HISTORY OF PRESENT ILLNESS|HPI)[:\s]*$",
        re.M | re.I)),
    ("major_procedures", re.compile(
        r"^(?:Major Surgical or Invasive Procedure)[:\s]*$", re.M | re.I)),
    ("past_medical_history", re.compile(
        r"^(?:Past Medical History|PAST MEDICAL HISTORY|PMH|PAST MEDICAL/SURGICAL HISTORY)[:\s]*$",
        re.M | re.I)),
    ("past_surgical_history", re.compile(
        r"^(?:Past Surgical History|PAST SURGICAL HISTORY|SURGICAL HISTORY)[:\s]*$",
        re.M | re.I)),
    ("social_history", re.compile(
        r"^(?:Social History|SOCIAL HISTORY)[:\s]*$", re.M | re.I)),
    ("family_history", re.compile(
        r"^(?:Family History|FAMILY HISTORY)[:\s]*$", re.M | re.I)),
    ("allergies", re.compile(
        r"^(?:Allergies|ALLERGIES)[:\s]*$", re.M | re.I)),
    ("medications_admission", re.compile(
        r"^(?:Medications on Admission|MEDICATIONS ON ADMISSION|MEDICATIONS)[:\s]*$",
        re.M | re.I)),
    ("physical_exam", re.compile(
        r"^(?:Physical Exam|PHYSICAL EXAM|PHYSICAL EXAMINATION)[:\s]*$",
        re.M | re.I)),
    ("pertinent_results", re.compile(
        r"^(?:Pertinent Results|PERTINENT RESULTS|LABS|PERTINENT LABS)[:\s]*$",
        re.M | re.I)),
    ("brief_hospital_course", re.compile(
        r"^(?:Brief Hospital Course|BRIEF HOSPITAL COURSE|Brief Course)[:\s]*$",
        re.M | re.I)),
    ("discharge_medications", re.compile(
        r"^(?:Discharge Medications|DISCHARGE MEDICATIONS)[:\s]*$", re.M | re.I)),
    ("discharge_disposition", re.compile(
        r"^(?:Discharge Disposition|DISCHARGE DISPOSITION)[:\s]*$", re.M | re.I)),
    ("discharge_diagnosis", re.compile(
        r"^(?:Discharge Diagnosis|DISCHARGE DIAGNOSIS)[:\s]*$", re.M | re.I)),
    ("discharge_condition", re.compile(
        r"^(?:Discharge Condition|DISCHARGE CONDITION)[:\s]*$", re.M | re.I)),
    ("discharge_instructions", re.compile(
        r"^(?:Discharge Instructions|DISCHARGE INSTRUCTIONS)[:\s]*$", re.M | re.I)),
    ("followup", re.compile(
        r"^(?:Followup Instructions|FOLLOWUP INSTRUCTIONS|FOLLOW UP)[:\s]*$",
        re.M | re.I)),
]

# ---------------------------------------------------------------------------
# Vital sign ranges for validation
# ---------------------------------------------------------------------------
_VITAL_RANGES = {
    "temperature": (95.0, 106.0),    # Fahrenheit (rejects HR/O2 misparses)
    "heart_rate": (20, 250),
    "systolic_bp": (50, 300),
    "diastolic_bp": (20, 200),
    "respiratory_rate": (4, 60),
    "o2_saturation": (70, 100),      # Rejects FiO2 values (50%, 60%)
    "pain_score": (0, 10),
}


def _in_range(value: Optional[float], vital_name: str) -> bool:
    """Check if a vital sign value is within plausible range."""
    if value is None:
        return False
    lo, hi = _VITAL_RANGES.get(vital_name, (float("-inf"), float("inf")))
    return lo <= value <= hi


# ---------------------------------------------------------------------------
# Section splitter
# ---------------------------------------------------------------------------
def split_sections(note_text: str) -> Dict[str, str]:
    """Split a MIMIC discharge note into named sections.

    Returns dict mapping canonical section name to text content.
    If no sections are detected, returns {"full_text": note_text}.
    """
    # Find all section header positions
    matches: List[Tuple[int, int, str]] = []  # (start, end, canonical_name)
    for canonical, pattern in _SECTION_PATTERNS:
        for m in pattern.finditer(note_text):
            matches.append((m.start(), m.end(), canonical))

    if not matches:
        return {"full_text": note_text}

    # Sort by position
    matches.sort(key=lambda x: x[0])

    sections: Dict[str, str] = {}
    # Add text before first section as "header"
    if matches[0][0] > 0:
        header = note_text[: matches[0][0]].strip()
        if header:
            sections["header"] = header

    for i, (start, end, name) in enumerate(matches):
        # Content runs from end of this header to start of next header
        next_start = matches[i + 1][0] if i + 1 < len(matches) else len(note_text)
        content = note_text[end:next_start].strip()
        # If duplicate section, concatenate (e.g., "Physical Exam:" followed
        # by "PHYSICAL EXAMINATION:" sub-header within the same note)
        if name in sections:
            sections[name] = sections[name] + "\n\n" + content
        else:
            sections[name] = content

    return sections


# ---------------------------------------------------------------------------
# Demographics extraction
# ---------------------------------------------------------------------------
_AGE_PATTERN = re.compile(
    r"(?:___|[\d]+)\s*(?:year[- ]old|y/?o|yo)\s+(male|female|man|woman|gentleman|lady)",
    re.I,
)
_SEX_HEADER = re.compile(r"Sex:\s*([MF])\b", re.I)
_GENDER_MAP = {
    "male": "M", "man": "M", "gentleman": "M",
    "female": "F", "woman": "F", "lady": "F",
    "m": "M", "f": "F",
}


def _extract_demographics(sections: Dict[str, str]) -> Demographics:
    demo = Demographics()

    # Sex from header
    header = sections.get("header", "")
    m = _SEX_HEADER.search(header)
    if m:
        demo.gender = m.group(1).upper()
        demo.gender_mentions.append(m.group(0).strip())

    # Age + gender mentions from HPI
    hpi = sections.get("hpi", "")
    for m in _AGE_PATTERN.finditer(hpi):
        demo.age_mentions.append(m.group(0).strip())
        g = _GENDER_MAP.get(m.group(1).lower())
        if g and not demo.gender:
            demo.gender = g
            demo.gender_mentions.append(m.group(1).strip())

    # Also check header for age pattern
    for m in _AGE_PATTERN.finditer(header):
        mention = m.group(0).strip()
        if mention not in demo.age_mentions:
            demo.age_mentions.append(mention)

    return demo


# ---------------------------------------------------------------------------
# Chief complaint extraction
# ---------------------------------------------------------------------------
_DURATION_PATTERN = re.compile(
    r"(?:for|x|over|since|past)\s+"
    r"(\d+\s*(?:day|week|month|year|hour|hr|min|minute)s?)",
    re.I,
)
_SEVERITY_PATTERN = re.compile(
    r"\b(severe|mild|moderate|worst|sharp|dull|constant|intermittent)\b", re.I
)
_ONSET_PATTERN = re.compile(
    r"\b(sudden|gradual|acute|subacute|insidious|abrupt)\b(?:\s+onset)?", re.I
)


def _extract_chief_complaint(sections: Dict[str, str]) -> ChiefComplaint:
    cc = ChiefComplaint()

    cc_text = sections.get("chief_complaint", "")
    if cc_text:
        # Take first line, strip whitespace
        cc.text = cc_text.split("\n")[0].strip().rstrip(".")

    # Parse duration/severity/onset from HPI
    hpi = sections.get("hpi", "")
    # Only look at first ~500 chars of HPI for these
    hpi_start = hpi[:500]

    m = _DURATION_PATTERN.search(hpi_start)
    if m:
        cc.duration = m.group(1).strip()

    m = _SEVERITY_PATTERN.search(hpi_start)
    if m:
        cc.severity = m.group(1).lower()

    m = _ONSET_PATTERN.search(hpi_start)
    if m:
        cc.onset = m.group(1).lower()

    return cc


# ---------------------------------------------------------------------------
# Vitals extraction
# ---------------------------------------------------------------------------

# Named vital patterns (label: value)
_NAMED_VITALS = [
    # Temperature
    (re.compile(
        r"(?:(?:Temp|T|Tmax)\s*[:=]?\s*)"
        r"(\d{2,3}\.?\d*)\s*(?:°?[FC]|PO|oral|rectal|axillary)?",
        re.I),
     "temperature"),
    # Heart rate (P/Pulse must not be preceded by B to avoid matching BP)
    (re.compile(
        r"(?:(?:HR|Heart Rate|Pulse)\s*[:=]?\s*|(?<![A-Za-z])P\s*[:=]\s*)"
        r"(\d{2,3})",
        re.I),
     "heart_rate"),
    # Blood pressure
    (re.compile(
        r"(?:(?:BP|Blood Pressure)\s*[:=]?\s*)"
        r"(\d{2,3})\s*/\s*(\d{2,3})",
        re.I),
     "blood_pressure"),
    # Respiratory rate
    (re.compile(
        r"(?:(?:RR|Resp(?:iratory)?\s*(?:Rate)?)\s*[:=]?\s*)"
        r"(\d{1,2})",
        re.I),
     "respiratory_rate"),
    # O2 saturation
    (re.compile(
        r"(?:(?:O2\s*[Ss]at|SpO2|SaO2|Sa|O2|Sat)\s*[:=]?\s*)"
        r"(\d{2,3})\s*%?",
        re.I),
     "o2_saturation"),
    # Pain score (rare in discharge notes)
    (re.compile(
        r"(?:(?:Pain)\s*[:=]?\s*)"
        r"(\d{1,2})\s*(?:/\s*10)?",
        re.I),
     "pain_score"),
]

# Compact vital format: T HR BP RR O2%  (HR before BP)
_COMPACT_VITALS_THR = re.compile(
    r"(\d{2,3}\.?\d*)"              # Temperature
    r"\s+[-,]?\s*"
    r"(\d{2,3}\.?\d*)"              # Heart rate
    r"\s+[-,]?\s*"
    r"(\d{2,3})\s*/\s*(\d{2,3})"   # SBP/DBP
    r"\s+[-,]?\s*"
    r"(\d{1,2})"                    # Respiratory rate
    r"\s+[-,]?\s*"
    r"(\d{2,3})\s*%?"               # O2 saturation
)

# Compact vital format: T BP HR RR O2%  (BP before HR)
_COMPACT_VITALS_TBP = re.compile(
    r"(\d{2,3}\.?\d*)"              # Temperature
    r"\s+[-,]?\s*"
    r"(\d{2,3})\s*/\s*(\d{2,3})"   # SBP/DBP
    r"\s+[-,]?\s*"
    r"(\d{2,3}\.?\d*)"              # Heart rate
    r"\s+[-,]?\s*"
    r"(\d{1,2})"                    # Respiratory rate
    r"\s+[-,]?\s*"
    r"(\d{2,3})\s*%?"               # O2 saturation
)


# Unlabeled O2 sat: standalone number followed by % (e.g., "98%RA", "96% RA")
_UNLABELED_O2 = re.compile(r"(?<!\d[/.])\b(\d{2,3})\s*%\s*(?:RA|NC|NRB|FM|CPAP|BiPAP|room air)?", re.I)


def _extract_vitals_named(text: str, vitals: Vitals) -> None:
    """Extract vitals using named patterns (HR:, BP:, etc.)."""
    for pattern, vital_name in _NAMED_VITALS:
        m = pattern.search(text)
        if not m:
            continue

        if vital_name == "blood_pressure":
            sbp, dbp = float(m.group(1)), float(m.group(2))
            if _in_range(sbp, "systolic_bp") and _in_range(dbp, "diastolic_bp"):
                if vitals.systolic_bp is None:
                    vitals.systolic_bp = sbp
                    vitals.diastolic_bp = dbp
                    vitals.bp_mentions.append(m.group(0).strip())
        elif vital_name == "temperature":
            val = float(m.group(1))
            if _in_range(val, "temperature"):
                if vitals.temperature is None:
                    vitals.temperature = val
                    vitals.temperature_mentions.append(m.group(0).strip())
        elif vital_name == "heart_rate":
            val = float(m.group(1))
            if _in_range(val, "heart_rate"):
                if vitals.heart_rate is None:
                    vitals.heart_rate = val
                    vitals.heart_rate_mentions.append(m.group(0).strip())
        elif vital_name == "respiratory_rate":
            val = float(m.group(1))
            if _in_range(val, "respiratory_rate"):
                if vitals.respiratory_rate is None:
                    vitals.respiratory_rate = val
                    vitals.rr_mentions.append(m.group(0).strip())
        elif vital_name == "o2_saturation":
            val = float(m.group(1))
            if _in_range(val, "o2_saturation"):
                if vitals.o2_saturation is None:
                    vitals.o2_saturation = val
                    vitals.o2sat_mentions.append(m.group(0).strip())
        elif vital_name == "pain_score":
            val = int(float(m.group(1)))
            if _in_range(val, "pain_score"):
                if vitals.pain_score is None:
                    vitals.pain_score = val
                    vitals.pain_mentions.append(m.group(0).strip())

    # Fallback: unlabeled O2 sat (e.g., "98%RA" without an "O2:" label)
    if vitals.o2_saturation is None:
        m = _UNLABELED_O2.search(text)
        if m:
            val = float(m.group(1))
            if _in_range(val, "o2_saturation"):
                vitals.o2_saturation = val
                vitals.o2sat_mentions.append(m.group(0).strip())


def _assign_compact_vitals(
    vitals: Vitals,
    temp_val: float, hr_val: float,
    sbp_val: float, dbp_val: float,
    rr_val: float, o2_val: float,
    mention: str,
) -> bool:
    """Validate and assign compact vitals. Returns True if BP was valid."""
    if not (_in_range(sbp_val, "systolic_bp") and _in_range(dbp_val, "diastolic_bp")):
        return False

    if _in_range(temp_val, "temperature") and vitals.temperature is None:
        vitals.temperature = temp_val
        vitals.temperature_mentions.append(mention)

    if _in_range(hr_val, "heart_rate") and vitals.heart_rate is None:
        vitals.heart_rate = hr_val
        vitals.heart_rate_mentions.append(mention)

    if vitals.systolic_bp is None:
        vitals.systolic_bp = sbp_val
        vitals.diastolic_bp = dbp_val
        vitals.bp_mentions.append(mention)

    if _in_range(rr_val, "respiratory_rate") and vitals.respiratory_rate is None:
        vitals.respiratory_rate = rr_val
        vitals.rr_mentions.append(mention)

    if _in_range(o2_val, "o2_saturation") and vitals.o2_saturation is None:
        vitals.o2_saturation = o2_val
        vitals.o2sat_mentions.append(mention)

    return True


def _extract_vitals_compact(text: str, vitals: Vitals) -> None:
    """Extract vitals from compact positional format.

    Tries two common orderings:
      1. T HR SBP/DBP RR O2%
      2. T SBP/DBP HR RR O2%
    """
    # Try T HR BP RR O2 first
    m = _COMPACT_VITALS_THR.search(text)
    if m:
        mention = m.group(0).strip()
        ok = _assign_compact_vitals(
            vitals,
            temp_val=float(m.group(1)),
            hr_val=float(m.group(2)),
            sbp_val=float(m.group(3)),
            dbp_val=float(m.group(4)),
            rr_val=float(m.group(5)),
            o2_val=float(m.group(6)),
            mention=mention,
        )
        if ok:
            return

    # Try T BP HR RR O2
    m = _COMPACT_VITALS_TBP.search(text)
    if m:
        mention = m.group(0).strip()
        _assign_compact_vitals(
            vitals,
            temp_val=float(m.group(1)),
            hr_val=float(m.group(4)),
            sbp_val=float(m.group(2)),
            dbp_val=float(m.group(3)),
            rr_val=float(m.group(5)),
            o2_val=float(m.group(6)),
            mention=mention,
        )


def _find_admission_exam(exam_text: str) -> str:
    """Find the admission exam portion of the Physical Exam section.

    Many notes have both admission and discharge exams. We want the first
    (admission) vitals since those correspond to ED presentation.
    """
    # Look for admission subsection header
    admission_markers = re.compile(
        r"(?:Admission|ADMISSION|ON ADMISSION|Admission exam|"
        r"Admission Physical Exam|ADMISSION PHYSICAL EXAM|"
        r"ED ADMISSION EXAM|Admission PE|"
        r"PHYSICAL EXAM ON ADMISSION)[:\s]*",
        re.I,
    )
    discharge_markers = re.compile(
        r"(?:Discharge|DISCHARGE|ON DISCHARGE|Discharge exam|"
        r"Discharge Physical Exam|DISCHARGE PHYSICAL EXAM|"
        r"Discharge PE|Day of Discharge|"
        r"PHYSICAL EXAM ON DISCHARGE)[:\s]*",
        re.I,
    )

    # Find admission section start
    adm_match = admission_markers.search(exam_text)
    # Find discharge section start
    dis_match = discharge_markers.search(exam_text)

    if adm_match:
        start = adm_match.end()
        # End at discharge section or end of text
        end = dis_match.start() if dis_match and dis_match.start() > start else len(exam_text)
        return exam_text[start:end]
    elif dis_match:
        # No explicit admission header - text before discharge marker is admission
        return exam_text[: dis_match.start()]
    else:
        # No subsection markers - use full exam text
        return exam_text


# Pattern to find the vitals line (VITALS:, VS:, Vital Signs:, etc.)
_VITALS_LINE = re.compile(
    r"^(?:VITALS?|VS|Vital Signs?)\s*[:=]\s*(.+)",
    re.M | re.I,
)

# BP pattern for use anywhere in a line (no label needed)
_BARE_BP = re.compile(r"(\d{2,3})\s*/\s*(\d{2,3})")


def _extract_vitals_from_vitals_line(text: str, vitals: Vitals) -> None:
    """Extract vitals from a line explicitly labelled VITALS/VS.

    This catches formats like:
      VITALS: 98.8 PO 137/90 75 20 100 Ra
      VS 98.4, 116, 61, 18, 100%RA
    by first extracting named values, then using the BP anchor to
    infer positional values around it.
    """
    m = _VITALS_LINE.search(text)
    if not m:
        return
    line = m.group(1).strip()

    # Try named patterns on just this line
    _extract_vitals_named(line, vitals)

    # If BP still missing, try bare BP pattern and named/compact on the line
    if vitals.systolic_bp is None:
        bp_m = _BARE_BP.search(line)
        if bp_m:
            sbp, dbp = float(bp_m.group(1)), float(bp_m.group(2))
            if _in_range(sbp, "systolic_bp") and _in_range(dbp, "diastolic_bp"):
                vitals.systolic_bp = sbp
                vitals.diastolic_bp = dbp
                vitals.bp_mentions.append(bp_m.group(0).strip())

                # Try to get temperature from start of line (before BP)
                pre_bp = line[:bp_m.start()]
                temp_m = re.search(r"(\d{2,3}\.\d)\s*(?:°?[FC]|PO)?", pre_bp)
                if temp_m and vitals.temperature is None:
                    val = float(temp_m.group(1))
                    if _in_range(val, "temperature"):
                        vitals.temperature = val
                        vitals.temperature_mentions.append(temp_m.group(0).strip())

                # Values after BP: HR RR O2 (or just numbers)
                post_bp = line[bp_m.end():]
                nums = re.findall(r"(\d{2,3})", post_bp)
                nums = [float(n) for n in nums]
                for val in nums:
                    if _in_range(val, "heart_rate") and vitals.heart_rate is None:
                        vitals.heart_rate = val
                    elif _in_range(val, "respiratory_rate") and vitals.respiratory_rate is None:
                        vitals.respiratory_rate = val
                    elif _in_range(val, "o2_saturation") and vitals.o2_saturation is None:
                        vitals.o2_saturation = val


def _extract_vitals(sections: Dict[str, str]) -> Vitals:
    """Extract vitals from Physical Exam section only."""
    vitals = Vitals()

    exam_text = sections.get("physical_exam", "")
    if not exam_text:
        return vitals

    # Find admission portion
    admission_text = _find_admission_exam(exam_text)

    # Try named patterns first (most reliable)
    _extract_vitals_named(admission_text, vitals)

    # Fill gaps with compact positional format
    _extract_vitals_compact(admission_text, vitals)

    # Fill remaining gaps from explicit VITALS/VS line
    _extract_vitals_from_vitals_line(admission_text, vitals)

    return vitals


# ---------------------------------------------------------------------------
# History extraction
# ---------------------------------------------------------------------------

def _parse_list_section(text: str, join_continuations: bool = False) -> List[str]:
    """Parse a section that contains a bulleted/numbered list into items.

    Parameters
    ----------
    join_continuations : bool
        If True, lines that start lowercase (no bullet) are joined to the
        previous item. Useful for free-text sections like Family History.
    """
    items = []
    for line in text.split("\n"):
        line = line.strip()
        # Skip empty lines and section sub-headers
        if not line or line.startswith("="):
            continue
        # Remove bullet markers
        had_bullet = bool(re.match(r"^[-*#•·]\s+|^\d+[.)]\s+", line))
        line = re.sub(r"^[-*#•·]\s*", "", line)
        line = re.sub(r"^\d+[.)]\s*", "", line)
        line = line.strip()
        if not line or line == "___" or len(line) <= 1:
            continue

        # Join continuation lines to previous item
        if (join_continuations and items and not had_bullet
                and line[0].islower()):
            items[-1] = items[-1].rstrip() + " " + line
        else:
            items.append(line)
    return items


def _extract_history(sections: Dict[str, str]) -> History:
    history = History()

    # Past medical history
    pmh = sections.get("past_medical_history", "")
    if pmh:
        history.conditions = _parse_list_section(pmh)

    # Medications on admission
    meds = sections.get("medications_admission", "")
    if meds:
        items = _parse_list_section(meds)
        # Filter non-medication lines
        history.medications = [
            m for m in items
            if not re.match(
                r"^(?:Prognosis:|RX\b|___:|Discharge Disposition|"
                r"Facility:|Completed by:)",
                m, re.I,
            )
        ]

    # Allergies
    allergies = sections.get("allergies", "")
    if allergies:
        items = _parse_list_section(allergies)
        # Filter out common non-allergy lines and section artifacts
        history.allergies = [
            a for a in items
            if not re.match(
                r"^(?:No Known|NKDA|None|Patient recorded as having No Known|"
                r"Attending:|Last dose|Service:)",
                a, re.I,
            )
        ]

    # Social history (always de-identified)
    social = sections.get("social_history", "")
    if social:
        stripped = social.strip()
        if stripped == "___" or not stripped:
            history.social = {"deidentified": True}
        else:
            history.social = {"deidentified": True, "raw": stripped}

    # Family history
    fh = sections.get("family_history", "")
    if fh:
        items = _parse_list_section(fh, join_continuations=True)
        # Filter non-contributory / non-informative entries
        history.family_history = [
            item for item in items
            if not re.search(
                r"(?:Non[- ]?contributory|Noncontributory|N/A|Denied|Unknown"
                r"|Reviewed\.?\s*None|None pertinent|not\s+(?:significant|relevant|pertinent))",
                item, re.I,
            )
            and item.lower().strip(".") not in ("none", "nc")
        ]

    return history


# ---------------------------------------------------------------------------
# Main extractor class
# ---------------------------------------------------------------------------

class ClinicalNoteExtractor:
    """Extract structured clinical facts from MIMIC-IV discharge notes.

    Extraction is regex-only: section splitting followed by field extraction
    for demographics, chief complaint, vitals, and history.
    """

    def __init__(self):
        pass

    def extract(self, note_text: str, **metadata) -> ClinicalFacts:
        """Extract clinical facts from a single discharge note.

        Parameters
        ----------
        note_text : str
            Full text of the discharge note.
        **metadata
            Additional fields to set on ClinicalFacts (note_id, stay_id, etc.).

        Returns
        -------
        ClinicalFacts
        """
        facts = ClinicalFacts(
            note_id=metadata.get("note_id"),
            stay_id=metadata.get("stay_id"),
            subject_id=metadata.get("subject_id"),
        )
        errors: List[str] = []

        # Tier 1: Split sections
        try:
            sections = split_sections(note_text)
        except Exception as e:
            errors.append(f"Section splitting failed: {e}")
            sections = {"full_text": note_text}

        # Tier 2: Regex extraction
        try:
            facts.demographics = _extract_demographics(sections)
        except Exception as e:
            errors.append(f"Demographics extraction failed: {e}")

        try:
            facts.chief_complaint = _extract_chief_complaint(sections)
        except Exception as e:
            errors.append(f"Chief complaint extraction failed: {e}")

        try:
            facts.vitals = _extract_vitals(sections)
        except Exception as e:
            errors.append(f"Vitals extraction failed: {e}")

        try:
            facts.history = _extract_history(sections)
        except Exception as e:
            errors.append(f"History extraction failed: {e}")

        facts.extraction_method = "regex"
        facts.extraction_errors = errors
        return facts

    def extract_batch(
        self,
        notes: List[Tuple[str, dict]],
        progress: bool = True,
    ) -> List[ClinicalFacts]:
        """Extract clinical facts from a batch of notes.

        Parameters
        ----------
        notes : list of (note_text, metadata_dict) tuples
        progress : bool
            Whether to show a progress bar.

        Returns
        -------
        list of ClinicalFacts
        """
        results = []
        iterator = notes

        if progress:
            try:
                from tqdm import tqdm
                iterator = tqdm(notes, desc="Extracting", unit="note")
            except ImportError:
                pass

        for note_text, meta in iterator:
            facts = self.extract(note_text, **meta)
            results.append(facts)

        return results
