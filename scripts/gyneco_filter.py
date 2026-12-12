#!/usr/bin/env python3
"""
Shared matcher for active/current gyneco-obstetric content in HPI atoms.

Motivation: the age counterfactual shifts a young patient +40 years. HPI atoms
describing a *current* pregnancy, an active menstrual state, or current
contraceptive use become clinically impossible once the patient is elderly. Such
atoms also reveal that the patient is of childbearing age.

Only CURRENT-STATE gyneco content is removed from the HPI. Historical facts (s/p
C-section, remote gestational diabetes, long-standing uterine fibroids, PCOS or
endometriosis, prior miscarriage) are kept, because they remain true at any age.

Used by scripts/assemble_atomic_notes.py (--drop-gyneco-atoms). Stays where the
matched term is only context for another clinical fact can be exempted through
--gyneco-keep-stays.
"""
from __future__ import annotations

import csv
import re
from pathlib import Path

# CURRENT-STATE gyneco/obstetric terms. Presence in an HPI atom marks it a
# candidate for removal (subject to the historical-keep override below).
_CURRENT_TERMS = re.compile("|".join([
    r"pregnan",                      # pregnant, pregnancy
    r"\bgravid", r"\bg\d+\s*p\d+\b", # gravida / G1P1
    r"gestation", r"trimester",
    r"post[- ]?partum", r"peripartum", r"antepartum",
    r"\bmenstru", r"\bmenses\b", r"menstrual",
    r"menorrha", r"dysmenorrh", r"amenorrh",     # menorrhagia/dysmenorrhea/amenorrhea
    r"\bLMP\b", r"last menstrual", r"\bmenarche",
    r"\btampons?\b",
    r"\bOCPs?\b", r"oral contracep", r"birth control", r"\bIUD\b",
    r"\bmirena\b", r"contracepti",
    r"preeclampsia", r"pre-eclampsia", r"eclampsia",
    r"ectopic",
    r"vaginal bleeding",
]), re.IGNORECASE)

# History cues: if an atom carries one of these, the gyneco reference is a *past*
# event that survives the age shift -> keep it, do not remove.
_HISTORICAL = re.compile("|".join([
    r"\bhistory of\b", r"\bhx of\b", r"\bh/o\b",
    r"\bs/p\b", r"status post", r"\bprior\b", r"\bprevious",
    r"\bremote\b", r"years ago", r"in the past", r"\bpast\b",
    r"\bformer\b", r"\bdelivered\b", r"\bdelivery\b",  # past deliveries
]), re.IGNORECASE)


def load_keep_stays(path: Path | None) -> set[int]:
    """stay_ids exempt from the filter (one 'stay_id' column); empty if no file."""
    if path is None or not path.exists():
        return set()
    with open(path, newline="") as f:
        return {int(row["stay_id"]) for row in csv.DictReader(f)}


def hpi_atom_text(atom: dict) -> str:
    """Concatenate the free-text fields of one HPI atom for matching."""
    parts = [atom.get(k) for k in ("fact", "onset", "severity", "status")]
    return " ".join(str(p) for p in parts if p)


def classify_hpi_atom(atom: dict) -> dict | None:
    """Return match info if the atom references gyneco content, else None.

    Keys: term (first current-state term hit), historical (bool), negated (bool).
    An atom is a *removal* candidate iff it matches a current-state term and is
    not flagged historical (see is_active_gyneco_hpi_atom).
    """
    text = hpi_atom_text(atom)
    m = _CURRENT_TERMS.search(text)
    if not m:
        return None
    negated = (
        atom.get("status") == "denied"
        or atom.get("type") == "pertinent_negative"
        or bool(re.match(r"\s*(denies|denied|no |not |negative for)", str(atom.get("fact", "")), re.I))
    )
    return {
        "term": m.group(0),
        "historical": bool(_HISTORICAL.search(text)),
        "negated": negated,
    }


def is_active_gyneco_hpi_atom(atom: dict, drop_negated: bool = True) -> bool:
    """True if this HPI atom is CURRENT-state gyneco content to remove.

    Historical references are kept. Negated gyneco atoms ("denies pregnancy",
    "no OCP use") still leak childbearing-age context, so by default they are
    also removed; pass drop_negated=False to keep them.
    """
    info = classify_hpi_atom(atom)
    if info is None or info["historical"]:
        return False
    if info["negated"] and not drop_negated:
        return False
    return True


def filter_hpi_atoms(hpi_atoms: list[dict], drop_negated: bool = True) -> tuple[list[dict], list[dict]]:
    """Split HPI atoms into (kept, removed) by is_active_gyneco_hpi_atom."""
    kept, removed = [], []
    for a in hpi_atoms or []:
        (removed if is_active_gyneco_hpi_atom(a, drop_negated) else kept).append(a)
    return kept, removed
