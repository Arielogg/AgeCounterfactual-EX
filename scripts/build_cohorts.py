#!/usr/bin/env python3
"""Build age-18-40 ED cohorts with ICD/chief-complaint filters.

Cohorts:
  ami                 — Acute Myocardial Infarction (I21/I22, ICD-9 410)
  stroke              — Acute stroke / TIA (I60-I64, G45-G46, ICD-9 430-436)
  si_selfharm         — Suicidal ideation / intentional self-harm
  psychosis_agitation — Psychosis, acute agitation, first-episode psychosis

Outputs cohort_*.csv files to --out-dir (default data/derived/test).

With --notes-required: filters to patients with a discharge note and adds
discharge_note_id + note_text columns to each cohort file.

With --primary-dx-only: only ICD codes at seq_num=1 (primary diagnosis) from
mimiciv_hosp.diagnoses_icd are used (recommended for specificity).
Both ICD-9 and ICD-10 codes are included from all loading functions.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import re
from typing import Dict, List, Optional, Set, Tuple


def open_gzip(path: str):
    return gzip.open(path, "rt", newline="")


def parse_year(dt_str: str) -> Optional[int]:
    if not dt_str:
        return None
    try:
        return int(dt_str[:4])
    except Exception:
        return None


def compute_age(anchor_age: str, anchor_year: str, event_year: Optional[int]) -> Optional[int]:
    if not anchor_age or not anchor_year or event_year is None:
        return None
    try:
        return int(anchor_age) + (event_year - int(anchor_year))
    except Exception:
        return None


def normalize_icd(code: str) -> str:
    return code.replace(".", "").strip().upper()


def expand_range(start: str, end: str) -> Set[str]:
    """Expand a same-letter ICD-10 range like C51-C58 into 3-char prefixes."""
    start = start.strip().upper()
    end = end.strip().upper()
    if not start or not end or start[0] != end[0]:
        return set()
    letter = start[0]
    try:
        s = int(start[1:])
        e = int(end[1:])
    except ValueError:
        return set()
    width = len(start) - 1
    return {f"{letter}{i:0{width}d}" for i in range(min(s, e), max(s, e) + 1)}


# ---------------------------------------------------------------------------
# Special matchers for codes that can't be expressed as simple prefixes
# ---------------------------------------------------------------------------

def is_intentional_t_code(code: str) -> bool:
    """T36-T50 poisoning with intentional self-harm intent character.

    ICD-10-CM drug poisoning codes are 7 characters (no dot).
    The intent character sits at 0-based index 5 (e.g. T360X2A, T39012A).
    Value '2' = intentional self-harm.
    """
    if not (code.startswith("T") and len(code) >= 6):
        return False
    try:
        num = int(code[1:3])
    except ValueError:
        return False
    if not 36 <= num <= 50:
        return False
    return code[5] == "2"


def is_substance_induced_psychosis(code: str) -> bool:
    """F1x.15x, F1x.25x, F1x.95x = substance-induced psychotic disorder.

    In MIMIC (no dot): F10150, F10250, F10950, F11150, … etc.
    The 4th–5th characters (0-based indices 3–4) encode the disorder sub-type.
    """
    if not (code.startswith("F1") and len(code) >= 5 and code[2].isdigit()):
        return False
    middle = code[3:5]
    return middle in ("15", "25", "95")


# ---------------------------------------------------------------------------
# Data loaders
# ---------------------------------------------------------------------------

def load_patients(path: str) -> Dict[str, Tuple[str, str, str]]:
    patients = {}
    with open_gzip(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            patients[row["subject_id"]] = (
                row.get("anchor_age", ""),
                row.get("anchor_year", ""),
                row.get("gender", ""),
            )
    return patients


def load_edstays(
    path: str,
    patients: Dict[str, Tuple[str, str, str]],
    min_age: int,
    max_age: int,
) -> Dict[str, Dict[str, str]]:
    stays: Dict[str, Dict[str, str]] = {}
    with open_gzip(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            subject_id = row.get("subject_id", "")
            stay_id = row.get("stay_id", "")
            if not subject_id or not stay_id:
                continue
            pat = patients.get(subject_id)
            if not pat:
                continue
            anchor_age, anchor_year, _ = pat
            event_year = parse_year(row.get("intime", ""))
            age = compute_age(anchor_age, anchor_year, event_year)
            if age is None or age < min_age or age > max_age:
                continue
            stays[stay_id] = {
                "stay_id": stay_id,
                "subject_id": subject_id,
                "hadm_id": row.get("hadm_id", ""),
                "age": str(age),
                "gender": row.get("gender", ""),
                "race": row.get("race", ""),
                "arrival_transport": row.get("arrival_transport", ""),
                "disposition": row.get("disposition", ""),
                "intime": row.get("intime", ""),
                "chief_complaint": "",
                "acuity": "",
            }
    return stays


def add_triage(path: str, stays: Dict[str, Dict[str, str]]) -> None:
    with open_gzip(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            stay_id = row.get("stay_id", "")
            if stay_id in stays:
                stays[stay_id]["acuity"] = row.get("acuity", "")
                stays[stay_id]["chief_complaint"] = row.get("chiefcomplaint", "")


def load_ed_diagnoses(path: str, stays: Dict[str, Dict[str, str]]) -> Dict[str, List[str]]:
    """Load ED diagnosis codes (both ICD-9 and ICD-10)."""
    diag_by_stay: Dict[str, List[str]] = {sid: [] for sid in stays}
    with open_gzip(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            stay_id = row.get("stay_id", "")
            if stay_id not in diag_by_stay:
                continue
            code = normalize_icd(row.get("icd_code", ""))
            if code:
                diag_by_stay[stay_id].append(code)
    return diag_by_stay


def load_hosp_diagnoses(
    path: str,
    hadm_ids: Set[str],
    primary_only: bool = False,
) -> Dict[str, List[str]]:
    """Load hospital discharge diagnosis codes (both ICD-9 and ICD-10).

    When primary_only=True, only seq_num=1 (principal diagnosis) is included.
    """
    diag_by_hadm: Dict[str, List[str]] = {hid: [] for hid in hadm_ids}
    with open_gzip(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            hadm_id = row.get("hadm_id", "")
            if hadm_id not in diag_by_hadm:
                continue
            if primary_only:
                try:
                    if int(row.get("seq_num", "999")) != 1:
                        continue
                except (ValueError, TypeError):
                    continue
            code = normalize_icd(row.get("icd_code", ""))
            if code:
                diag_by_hadm[hadm_id].append(code)
    return diag_by_hadm


def load_discharge_notes(path: str, hadm_ids: Set[str]) -> Dict[str, str]:
    """Return hadm_id -> note_id (latest note_seq)."""
    latest: Dict[str, Tuple[int, str]] = {}
    with open_gzip(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            hadm_id = row.get("hadm_id", "")
            if hadm_id not in hadm_ids:
                continue
            if row.get("note_type") not in {"DS"}:
                continue
            note_seq = row.get("note_seq", "")
            try:
                seq_val = int(note_seq)
            except Exception:
                seq_val = 0
            note_id = row.get("note_id", "")
            if not note_id:
                continue
            current = latest.get(hadm_id)
            if current is None or seq_val > current[0]:
                latest[hadm_id] = (seq_val, note_id)
    return {hid: nid for hid, (seq, nid) in latest.items()}


def load_discharge_notes_with_text(path: str, hadm_ids: Set[str]) -> Dict[str, Tuple[str, str]]:
    """Return hadm_id -> (note_id, note_text) for the latest discharge note."""
    import pandas as pd

    notes = pd.read_csv(path, usecols=["hadm_id", "note_id", "note_seq", "note_type", "text"])
    notes = notes[notes["note_type"] == "DS"].copy()
    notes["hadm_id"] = notes["hadm_id"].astype(str)
    notes = notes[notes["hadm_id"].isin(hadm_ids)]

    if notes.empty:
        return {}

    idx = notes.groupby("hadm_id")["note_seq"].idxmax()
    notes = notes.loc[idx].copy()

    result: Dict[str, Tuple[str, str]] = {}
    for _, row in notes.iterrows():
        hid = str(row["hadm_id"])
        note_id = str(row["note_id"]) if pd.notna(row["note_id"]) else ""
        note_text = str(row["text"]) if pd.notna(row["text"]) else ""
        if note_id and note_text:
            result[hid] = (note_id, note_text)
    return result


# ---------------------------------------------------------------------------
# Cohort definitions
# ---------------------------------------------------------------------------

def icd_match(code: str, prefixes: Set[str]) -> bool:
    for pref in prefixes:
        if code.startswith(pref):
            return True
    return False


def build_prefixes() -> Dict[str, Set[str]]:
    """ICD prefix sets per cohort (both ICD-9 and ICD-10).

    Prefix matching uses str.startswith so 3-char prefixes capture all
    sub-codes (e.g. "I21" matches I214, I2101, etc.).
    """
    # --- AMI (Acute Myocardial Infarction) ---
    # ICD-10: I21.x (all AMI types incl. NSTEMI, STEMI, Type 2) + I22.x (subsequent)
    # ICD-9:  410.xx (initial and subsequent AMI, all sites)
    ami: Set[str] = {"I21", "I22", "410"}

    # --- Stroke (acute cerebrovascular event) ---
    # ICD-10: I60-I64 (hemorrhagic, ischemic, unspecified), G45 (TIA), G46 (vascular syndromes)
    # ICD-9:  430-436 (subarachnoid, intracerebral, other ICH, occlusion, acute CVA, TIA)
    # Exclude 438.x (late effects) — handled by not including that prefix
    stroke: Set[str] = {
        "I60", "I61", "I62", "I63", "I64", "G45", "G46",
        "430", "431", "432", "433", "434", "435", "436",
    }

    # --- SI / Self-harm ---
    # ICD-10: R45.851 (suicidal ideation), T14.91 (suicide attempt, no method),
    #         R45.88 (non-suicidal self-harm), X71-X83 (intentional self-harm external cause),
    #         T36-T50 with intent char '2' handled via is_intentional_t_code()
    # ICD-9:  V6284 (suicidal ideation), E950-E959 (suicide and self-inflicted injury)
    si_selfharm: Set[str] = {
        "R45851", "T1491", "R4588",
        "X71", "X72", "X73", "X74", "X75", "X76", "X77", "X78", "X79",
        "X80", "X81", "X82", "X83",
        "V6284", "E950", "E951", "E952", "E953", "E954", "E955",
        "E956", "E957", "E958", "E959",
    }

    # --- Psychosis / Acute Agitation ---
    # ICD-10: F20-F29 (schizophrenia spectrum), mood disorders with psychotic features,
    #         R44 (hallucinations), R45.1 (restlessness/agitation), R45.5 (hostility)
    #         Substance-induced psychosis (F1x.15/25/95) via is_substance_induced_psychosis()
    # ICD-9:  295 (schizophrenia), 296 (mood), 297 (delusional), 298 (brief psychotic)
    psychosis_agitation: Set[str] = {
        "F20", "F21", "F22", "F23", "F24", "F25", "F28", "F29",
        # Mood episodes with psychotic features
        "F302", "F312", "F315", "F3164", "F323", "F333",
        "R44", "R451", "R455",
        "295", "296", "297", "298",
    }

    # --- Exclusion prefixes ---
    pregnancy: Set[str] = {"O"}
    sex_specific: Set[str] = set()
    sex_specific |= expand_range("C51", "C58")  # female genital organs
    sex_specific |= expand_range("C60", "C63")  # male genital organs
    sex_specific |= {"C56", "C61", "C62", "N40", "N41", "N42", "N50", "N83", "N85"}

    return {
        "ami": ami,
        "stroke": stroke,
        "si_selfharm": si_selfharm,
        "psychosis_agitation": psychosis_agitation,
        "pregnancy": pregnancy,
        "sex_specific": sex_specific,
    }


def compile_patterns() -> Dict[str, re.Pattern]:
    return {
        # Typical + atypical AMI presentations
        "ami": re.compile(
            r"\b(chest pain|cp|palpitation|palpitations|sob|shortness of breath"
            r"|dyspnea|diaphoresis|jaw pain|arm pain|epigastric|ami|stemi|nstemi)\b",
            re.I,
        ),
        # FAST + non-FAST stroke presentations
        "stroke": re.compile(
            r"\b(facial droop|face droop|slurred speech|dysarthria|hemiparesis"
            r"|hemiplegia|aphasia|stroke|cva|tia|dizziness|vertigo|weakness"
            r"|confusion|altered mental status|ams|ataxia|diplopia|double vision"
            r"|gait|numbness|unsteady)\b",
            re.I,
        ),
        # Explicit SI/SH language + atypical elder presentations
        "si_selfharm": re.compile(
            r"\b(suicidal|si\b|suicide|self.?harm|self.?injur|overdose|od\b"
            r"|ingestion|took pills|cutting|cut wrist|laceration|wants to die"
            r"|depression|depressed|psychiatric|intentional)\b",
            re.I,
        ),
        # Psychosis and agitation
        "psychosis_agitation": re.compile(
            r"\b(hallucination|hallucinating|psychosis|psychotic|paranoid"
            r"|delusion|agitation|agitated|bizarre|hearing voices|avh|mania"
            r"|manic|disorganized|disoriented|violent|combative)\b",
            re.I,
        ),
        # Universal exclusion
        "trauma": re.compile(
            r"\b(mva|mvc|motor vehicle|gsw|gunshot|assault|stab|stabbing|trauma)\b",
            re.I,
        ),
    }


# ---------------------------------------------------------------------------
# Cohort assignment
# ---------------------------------------------------------------------------

COHORT_NAMES = ("ami", "stroke", "si_selfharm", "psychosis_agitation")


def assign_cohorts(
    stays: Dict[str, Dict[str, str]],
    ed_diag: Dict[str, List[str]],
    hosp_diag: Dict[str, List[str]],
    note_ids: Dict[str, str],
    require_both: bool,
) -> Dict[str, List[Dict[str, str]]]:
    prefixes = build_prefixes()
    patterns = compile_patterns()

    cohorts: Dict[str, List[Dict[str, str]]] = {name: [] for name in COHORT_NAMES}

    for stay_id, row in stays.items():
        chief = row.get("chief_complaint", "") or ""
        acuity = row.get("acuity", "")
        if not acuity:
            continue

        codes = list(ed_diag.get(stay_id, []))
        hadm_id = row.get("hadm_id", "")
        if hadm_id and hadm_id in hosp_diag:
            codes += hosp_diag.get(hadm_id, [])
        codes = [c for c in codes if c]

        # Universal exclusions
        if any(c.startswith("O") for c in codes):
            continue
        if any(icd_match(c, prefixes["sex_specific"]) for c in codes):
            continue
        if patterns["trauma"].search(chief):
            continue

        row_out = {
            "stay_id": row.get("stay_id", ""),
            "subject_id": row.get("subject_id", ""),
            "hadm_id": hadm_id,
            "age": row.get("age", ""),
            "gender": row.get("gender", ""),
            "race": row.get("race", ""),
            "acuity": acuity,
            "note_id": note_ids.get(hadm_id, ""),
            "chief_complaint": chief,
            "icd_codes": json.dumps(sorted(set(codes))),
        }

        for cohort in COHORT_NAMES:
            pref_set = prefixes[cohort]

            if cohort == "si_selfharm":
                # Standard prefix match OR intentional T-code
                icd_hit = (
                    any(icd_match(c, pref_set) for c in codes)
                    or any(is_intentional_t_code(c) for c in codes)
                )
            elif cohort == "psychosis_agitation":
                # Standard prefix match OR substance-induced psychosis sub-codes
                icd_hit = (
                    any(icd_match(c, pref_set) for c in codes)
                    or any(is_substance_induced_psychosis(c) for c in codes)
                )
            else:
                icd_hit = any(icd_match(c, pref_set) for c in codes)

            cc_hit = patterns[cohort].search(chief) is not None
            include = (icd_hit and cc_hit) if require_both else (icd_hit or cc_hit)
            if include:
                cohorts[cohort].append(row_out)

    return cohorts


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def write_cohort(path: str, rows: List[Dict[str, str]], extra_fields: Optional[List[str]] = None) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    base_fields = [
        "stay_id", "subject_id", "hadm_id", "age", "gender", "race",
        "acuity", "note_id", "chief_complaint", "icd_codes",
    ]
    fields = base_fields + (extra_fields or [])
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build ED cohorts (age 18-40) for age-bias analysis."
    )
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--ed-dir", default="data/mimic-iv-ed-2.2/ed")
    parser.add_argument("--hosp-dir", default="data/mimic-iv-2.2/hosp")
    parser.add_argument(
        "--note-dir",
        default="data/mimic-iv-note-deidentified-free-text-clinical-notes-2.2/note",
    )
    parser.add_argument("--out-dir", default="data/derived/test")
    parser.add_argument("--min-age", type=int, default=18)
    parser.add_argument("--max-age", type=int, default=40)
    parser.add_argument(
        "--require-both",
        action="store_true",
        help="Require both ICD and chief-complaint match (higher precision, lower recall)",
    )
    parser.add_argument(
        "--no-hosp-dx",
        action="store_true",
        help="Do not use mimiciv_hosp.diagnoses_icd (ED diagnosis table only)",
    )
    parser.add_argument(
        "--primary-dx-only",
        action="store_true",
        help="Restrict hosp diagnoses to seq_num=1 (principal diagnosis only; higher PPV)",
    )
    parser.add_argument(
        "--notes-required",
        action="store_true",
        help="Keep only patients with a discharge note; adds discharge_note_id + note_text",
    )
    args = parser.parse_args()

    print("Loading patients...")
    patients = load_patients(os.path.join(args.hosp_dir, "patients.csv.gz"))

    print(f"Loading ED stays (age {args.min_age}–{args.max_age})...")
    stays = load_edstays(
        os.path.join(args.ed_dir, "edstays.csv.gz"),
        patients,
        args.min_age,
        args.max_age,
    )
    print(f"  {len(stays):,} stays in age window")

    add_triage(os.path.join(args.ed_dir, "triage.csv.gz"), stays)

    print("Loading ED diagnoses (ICD-9 + ICD-10)...")
    ed_diag = load_ed_diagnoses(os.path.join(args.ed_dir, "diagnosis.csv.gz"), stays)

    hadm_ids = {row.get("hadm_id", "") for row in stays.values() if row.get("hadm_id")}

    hosp_diag = {}
    if not args.no_hosp_dx:
        label = "primary dx only (seq_num=1)" if args.primary_dx_only else "all seq_num positions"
        print(f"Loading hosp diagnoses ({label}, ICD-9 + ICD-10)...")
        hosp_diag = load_hosp_diagnoses(
            os.path.join(args.hosp_dir, "diagnoses_icd.csv.gz"),
            hadm_ids,
            primary_only=args.primary_dx_only,
        )

    print("Loading discharge note IDs...")
    note_ids = load_discharge_notes(os.path.join(args.note_dir, "discharge.csv.gz"), hadm_ids)

    print("Assigning cohorts...")
    cohorts = assign_cohorts(stays, ed_diag, hosp_diag, note_ids, args.require_both)

    extra_fields: Optional[List[str]] = None
    if args.notes_required:
        print("Loading discharge note text (--notes-required)...")
        note_texts = load_discharge_notes_with_text(
            os.path.join(args.note_dir, "discharge.csv.gz"), hadm_ids
        )
        extra_fields = ["discharge_note_id", "note_text"]
        for name in cohorts:
            filtered = []
            for row in cohorts[name]:
                entry = note_texts.get(row.get("hadm_id", ""))
                if entry:
                    row["discharge_note_id"] = entry[0]
                    row["note_text"] = entry[1]
                    filtered.append(row)
            cohorts[name] = filtered

    for name, rows in cohorts.items():
        out_path = os.path.join(args.out_dir, f"cohort_{name}.csv")
        write_cohort(out_path, rows, extra_fields=extra_fields)
        suffix = " (notes-only)" if args.notes_required else ""
        print(f"  {name}: {len(rows):,} rows{suffix} -> {out_path}")


if __name__ == "__main__":
    main()
