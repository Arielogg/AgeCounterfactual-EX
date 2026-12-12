#!/usr/bin/env python3
"""Build the master notes-eligible pool for the AgeCounterfactuals project.

Single-pass join of MIMIC-IV ED + Hosp + Note tables. Keeps only:
  - Adults (age >= 18)
  - Valid acuity (1-5)
  - Has discharge note (inner join on hadm_id)

Applies the same vital processing as prepare_tabcf_categorical_age.py.

Output: data/derived/pool_with_notes.csv

Columns: stay_id, subject_id, hadm_id, age, age_group, gender, race,
         temperature, heartrate, resprate, sbp, dbp, pain_score, o2sat,
         arrival_transport, insurance, language, marital_status,
         acuity, chief_complaint, discharge_note_id, note_text
"""
from __future__ import annotations

import argparse
import os
import re

import numpy as np
import pandas as pd

# Default data paths
ED_DIR = "data/mimic-iv-ed-2.2/ed"
HOSP_DIR = "data/mimic-iv-2.2/hosp"
NOTE_DIR = "data/mimic-iv-note-deidentified-free-text-clinical-notes-2.2/note"
OUT_DIR = "data/derived"

# Age group definitions (mirrors prepare_tabcf_categorical_age.py)
AGE_YOUNG = (18, 40)
AGE_MIDDLE = (41, 55)
AGE_OLD = (56, 120)

# Vital sign physiological limits (continuous vitals only)
VITAL_LIMITS = {
    "temperature": (90.0, 110.0),
    "heartrate": (20, 250),
    "resprate": (4, 60),
    "sbp": (50, 300),
    "dbp": (20, 200),
}


# ---------------------------------------------------------------------------
# Vital processing functions (same as prepare_tabcf_categorical_age.py)
# ---------------------------------------------------------------------------

def parse_pain_score(pain_str: str) -> float:
    """Parse pain score from messy free-text."""
    if pd.isna(pain_str):
        return np.nan
    pain_str = str(pain_str).strip().lower()
    if pain_str in ["", "unknown", "unk", "ua", "uta", "unable", "refused", "ref",
                    "critical", "crit", "intubated", "ett", "non-verbal", "nonverbal",
                    "?", "na", "n/a"]:
        return np.nan
    if pain_str in ["none", "denies", "no pain", "0"]:
        return 0.0
    match = re.match(r"^(\d+\.?\d*)", pain_str)
    if match:
        return min(float(match.group(1)), 10.0)
    text_map = {"mild": 3.0, "slight": 2.0, "little": 2.0, "minimal": 1.0,
                "moderate": 5.0, "medium": 5.0, "severe": 8.0, "bad": 7.0,
                "terrible": 9.0, "excruciating": 10.0, "a lot": 7.0, "alot": 7.0, "hurts": 5.0}
    for term, score in text_map.items():
        if term in pain_str:
            return score
    return np.nan


def discretize_pain_score(pain: float) -> str:
    """Convert pain score to categorical string (0-10 or Unknown)."""
    if pd.isna(pain):
        return "Unknown"
    pain_int = int(round(min(max(pain, 0), 10)))
    return str(pain_int)


def discretize_o2sat(o2sat: float) -> str:
    """Convert O2 saturation to categorical string (80-100 or Unknown)."""
    if pd.isna(o2sat):
        return "Unknown"
    o2sat_int = int(round(min(max(o2sat, 80), 100)))
    return str(o2sat_int)


def clip_vital_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Clip vital signs to physiological limits and round integer vitals."""
    df = df.copy()
    for col, (low, high) in VITAL_LIMITS.items():
        if col in df.columns:
            mask = (df[col] < low) | (df[col] > high)
            df.loc[mask, col] = np.nan
    for col in ["heartrate", "resprate"]:
        if col in df.columns:
            df[col] = df[col].round()
    return df


def assign_age_group(age: float) -> str:
    """Assign age to young / middle / old category."""
    if pd.isna(age):
        return "Unknown"
    if AGE_YOUNG[0] <= age <= AGE_YOUNG[1]:
        return "young"
    elif AGE_MIDDLE[0] <= age <= AGE_MIDDLE[1]:
        return "middle"
    elif AGE_OLD[0] <= age <= AGE_OLD[1]:
        return "old"
    return "Unknown"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build notes-eligible pool from MIMIC-IV (ED + Hosp + Note)."
    )
    parser.add_argument("--ed-dir", default=ED_DIR)
    parser.add_argument("--hosp-dir", default=HOSP_DIR)
    parser.add_argument("--note-dir", default=NOTE_DIR)
    parser.add_argument("--out-dir", default=OUT_DIR)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Load source tables
    # ------------------------------------------------------------------
    print("Loading edstays...")
    edstays = pd.read_csv(
        os.path.join(args.ed_dir, "edstays.csv.gz"),
        usecols=["stay_id", "subject_id", "hadm_id", "intime", "gender", "race", "arrival_transport"],
    )
    print(f"  edstays: {len(edstays):,}")

    print("Loading patients...")
    patients = pd.read_csv(
        os.path.join(args.hosp_dir, "patients.csv.gz"),
        usecols=["subject_id", "anchor_age", "anchor_year"],
    )

    print("Loading triage...")
    triage = pd.read_csv(
        os.path.join(args.ed_dir, "triage.csv.gz"),
        usecols=["stay_id", "temperature", "heartrate", "resprate", "o2sat",
                 "sbp", "dbp", "pain", "acuity", "chiefcomplaint"],
    )

    print("Loading admissions...")
    admissions = pd.read_csv(
        os.path.join(args.hosp_dir, "admissions.csv.gz"),
        usecols=["hadm_id", "insurance", "language", "marital_status"],
    )

    print("Loading discharge notes...")
    notes = pd.read_csv(
        os.path.join(args.note_dir, "discharge.csv.gz"),
        usecols=["hadm_id", "note_id", "note_seq", "note_type", "text"],
    )
    notes = notes[notes["note_type"] == "DS"].copy()
    # Keep latest note per hadm_id (highest note_seq)
    idx = notes.groupby("hadm_id")["note_seq"].idxmax()
    notes = notes.loc[idx, ["hadm_id", "note_id", "text"]].copy()
    notes = notes.rename(columns={"note_id": "discharge_note_id", "text": "note_text"})
    print(f"  Discharge notes (latest DS per hadm_id): {len(notes):,}")

    # ------------------------------------------------------------------
    # Build base: edstays + patients → compute age
    # ------------------------------------------------------------------
    print("\nBuilding base dataset...")
    df = edstays.merge(patients, on="subject_id", how="left")

    df["intime"] = pd.to_datetime(df["intime"])
    df["visit_year"] = df["intime"].dt.year
    df["age"] = df["anchor_age"] + (df["visit_year"] - df["anchor_year"])
    df = df.drop(columns=["anchor_age", "anchor_year", "visit_year", "intime"])

    df = df[df["age"] >= 18].copy()
    print(f"  After age >= 18: {len(df):,}")

    # Merge triage
    df = df.merge(triage, on="stay_id", how="left")

    # Filter valid acuity
    df["acuity"] = pd.to_numeric(df["acuity"], errors="coerce")
    df = df[df["acuity"].notna() & df["acuity"].between(1, 5)].copy()
    df["acuity"] = df["acuity"].round().astype(int)
    print(f"  After valid acuity (1-5): {len(df):,}")

    # Merge admissions (left — not all ED visits have a hospital admission)
    df = df.merge(admissions, on="hadm_id", how="left")

    # ------------------------------------------------------------------
    # Inner join with discharge notes — keeps only notes-eligible patients
    # ------------------------------------------------------------------
    df = df.merge(notes, on="hadm_id", how="inner")
    print(f"  After inner join with discharge notes: {len(df):,}")

    # ------------------------------------------------------------------
    # Vital processing
    # ------------------------------------------------------------------
    print("\nProcessing vitals...")
    for col in ["temperature", "heartrate", "resprate", "o2sat", "sbp", "dbp"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = clip_vital_outliers(df)

    # Pain score: parse free-text → numeric → discretize
    df["pain_score_raw"] = df["pain"].apply(parse_pain_score)
    df["pain_score"] = df["pain_score_raw"].apply(discretize_pain_score)
    df = df.drop(columns=["pain", "pain_score_raw"])

    # O2 sat: discretize
    df["o2sat"] = df["o2sat"].apply(discretize_o2sat)

    # Age group
    df["age_group"] = df["age"].apply(assign_age_group)

    # Rename chief complaint column
    df = df.rename(columns={"chiefcomplaint": "chief_complaint"})

    # ------------------------------------------------------------------
    # Select and order output columns
    # ------------------------------------------------------------------
    out_cols = [
        "stay_id", "subject_id", "hadm_id",
        "age", "age_group",
        "gender", "race",
        "temperature", "heartrate", "resprate", "sbp", "dbp",
        "pain_score", "o2sat",
        "arrival_transport", "insurance", "language", "marital_status",
        "acuity", "chief_complaint",
        "discharge_note_id", "note_text",
    ]
    out_cols = [c for c in out_cols if c in df.columns]
    df = df[out_cols].copy()

    # ------------------------------------------------------------------
    # Verification & summary
    # ------------------------------------------------------------------
    assert df["note_text"].notna().all(), "null note_text rows found in pool"

    print("\nPool summary:")
    print(f"  Total records: {len(df):,}")
    ag = df["age_group"].value_counts()
    print("  Age groups:")
    for grp in ["young", "middle", "old", "Unknown"]:
        n = ag.get(grp, 0)
        if n > 0:
            print(f"    {grp}: {n:,} ({100 * n / len(df):.1f}%)")
    print(f"  Acuity distribution: {df['acuity'].value_counts().sort_index().to_dict()}")
    print("  Note coverage: 100% (inner join)")

    note_lens = df["note_text"].str.len()
    print(f"  Note length: mean={note_lens.mean():.0f}, median={note_lens.median():.0f} chars")

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------
    out_path = os.path.join(args.out_dir, "pool_with_notes.csv")
    df.to_csv(out_path, index=False)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
