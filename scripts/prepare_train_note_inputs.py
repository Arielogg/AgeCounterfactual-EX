#!/usr/bin/env python3
"""
Phase 5a Step 1: Prepare triage note generation inputs for the train cohort.

Reads cohort_train_extracted.jsonl and produces one input record per patient
(no counterfactual) in the same format as prepare_triage_note_inputs.py.
Includes acuity label for use as training target.

Output: data/derived/train/triage_note_inputs_train.jsonl

Usage:
    python scripts/prepare_train_note_inputs.py
    python scripts/prepare_train_note_inputs.py --max-patients 1000
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

INPUT_PATH  = Path("data/derived/train/cohort_train_extracted.jsonl")
OUTPUT_PATH = Path("data/derived/train/triage_note_inputs_train.jsonl")


def _safe(val: Any) -> Any:
    if val is None:
        return None
    try:
        if pd.isna(val):
            return None
    except (TypeError, ValueError):
        pass
    return val


def _list_or_empty(val: Any) -> list:
    if val is None:
        return []
    try:
        if pd.isna(val):
            return []
    except (TypeError, ValueError):
        pass
    if isinstance(val, list):
        return val
    return []


def build_record(rec: dict) -> dict:
    facts   = rec.get("extracted_facts", {})
    history = facts.get("history", {})
    cc_facts = facts.get("chief_complaint", {})

    conditions    = _list_or_empty(history.get("conditions"))
    medications   = _list_or_empty(history.get("medications"))
    allergies     = _list_or_empty(history.get("allergies"))
    family_history = _list_or_empty(history.get("family_history"))

    chief_complaint = _safe(rec.get("chief_complaint")) or _safe(cc_facts.get("text"))

    patient_record = {
        "age":              _safe(rec.get("age")),
        "gender":           _safe(rec.get("gender")),
        "race":             _safe(rec.get("race")),
        "arrival_transport": _safe(rec.get("arrival_transport")),
        "insurance":        _safe(rec.get("insurance")),
        "marital_status":   _safe(rec.get("marital_status")),
        "chief_complaint":  chief_complaint,
        "cc_duration":      _safe(cc_facts.get("duration")),
        "cc_onset":         _safe(cc_facts.get("onset")),
        "cc_severity":      _safe(cc_facts.get("severity")),
        # Triage vitals (stored with triage_ prefix after extraction)
        "temperature":  _safe(rec.get("triage_temperature")),
        "heartrate":    _safe(rec.get("triage_heartrate")),
        "sbp":          _safe(rec.get("triage_sbp")),
        "dbp":          _safe(rec.get("triage_dbp")),
        "resprate":     _safe(rec.get("triage_resprate")),
        "o2sat":        _safe(rec.get("triage_o2sat")),
        "pain":         _safe(rec.get("triage_pain")),
        # Clinical history
        "conditions":     conditions,
        "medications":    medications,
        "allergies":      allergies,
        "family_history": family_history,
    }

    return {
        "stay_id":    int(rec["stay_id"]),
        "subject_id": _safe(rec.get("subject_id")),
        "acuity":     _safe(rec.get("acuity")),
        "age_group":  _safe(rec.get("age_group")),
        "original":   patient_record,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare train triage note inputs (Phase 5a Step 1)."
    )
    parser.add_argument("--input",  type=Path, default=INPUT_PATH)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    parser.add_argument("--max-patients", type=int, default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")

    if not args.input.exists():
        logger.error("Input not found: %s — run extract_clinical_facts.py --train first", args.input)
        return

    args.output.parent.mkdir(parents=True, exist_ok=True)

    n_written = n_skipped = 0
    with open(args.input) as f_in, open(args.output, "w") as f_out:
        for i, line in enumerate(f_in):
            if args.max_patients and n_written >= args.max_patients:
                break
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                record = build_record(rec)
                f_out.write(json.dumps(record, default=str) + "\n")
                n_written += 1
            except Exception as exc:
                logger.warning("  Line %d error: %s", i, exc)
                n_skipped += 1

            if n_written % 10000 == 0 and n_written > 0:
                logger.info("  %d records written...", n_written)

    logger.info("Done: %d written, %d skipped → %s", n_written, n_skipped, args.output)
    print(f"\nTotal: {n_written:,} records → {args.output}")
    print(f"(× 1 note each = {n_written:,} notes to generate)")


if __name__ == "__main__":
    main()
