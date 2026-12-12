#!/usr/bin/env python3
"""
Phase 3 Step 1: Prepare triage note generation inputs.

Joins extracted JSONL (Phase 2) with counterfactual CSV (Phase 1) per cohort
and produces a flat JSONL where each line has everything needed to build
both prompts (original + CF) for one patient.

Output: data/derived/test/triage_note_inputs_{cohort}.jsonl

Usage:
    python scripts/prepare_triage_note_inputs.py --cohorts all
    python scripts/prepare_triage_note_inputs.py --cohorts ami stroke
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

COHORTS = ["ami", "stroke", "si_selfharm", "psychosis_agitation"]
DATA_DIR = Path("data/derived/test")

# Age shift applied in Phase 1
AGE_SHIFT = 40

# Counterfactual CSV columns for vitals and categoricals
CF_CONTINUOUS_VITALS = ["temperature", "heartrate", "resprate", "sbp", "dbp"]
CF_DISCRETE_VITALS = ["pain_score", "o2sat"]  # stored as _original/_cf in tabcf CSV
CF_CATEGORICALS = ["insurance", "marital_status", "arrival_transport"]


def _safe(val: Any) -> Any:
    """Convert NaN/NaT to None for JSON serialisation."""
    if val is None:
        return None
    try:
        if pd.isna(val):
            return None
    except (TypeError, ValueError):
        pass
    return val


def _list_or_empty(val: Any) -> list:
    """Ensure a value is a list; handle NaN / None gracefully."""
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


def load_extracted_jsonl(path: Path) -> dict[int, dict]:
    """Load extracted JSONL into a dict keyed by stay_id."""
    records: dict[int, dict] = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            sid = int(rec["stay_id"])
            records[sid] = rec
    logger.info("  Loaded %d extracted records from %s", len(records), path)
    return records


def load_counterfactuals(path: Path) -> pd.DataFrame:
    """Load counterfactual CSV and return indexed by stay_id."""
    df = pd.read_csv(path)
    df["stay_id"] = df["stay_id"].astype(int)
    logger.info("  Loaded %d counterfactual rows from %s", len(df), path)
    return df.set_index("stay_id")


def build_patient_record(
    stay_id: int,
    extracted: dict,
    cf_row: pd.Series,
    cohort: str,
) -> dict:
    """Build the combined record for a single patient."""
    facts = extracted.get("extracted_facts", {})
    cc_facts = facts.get("chief_complaint", {})
    history = facts.get("history", {})

    # Shared clinical history (same for original and CF)
    conditions = _list_or_empty(history.get("conditions"))
    medications = _list_or_empty(history.get("medications"))
    allergies = _list_or_empty(history.get("allergies"))
    family_history = _list_or_empty(history.get("family_history"))

    # Chief complaint text from triage (top-level field) or extracted facts
    chief_complaint = _safe(extracted.get("chief_complaint")) or _safe(cc_facts.get("text"))

    # Common demographics (immutable)
    gender = _safe(extracted.get("gender"))
    race = _safe(extracted.get("race"))

    # Original triage vitals (triage_ prefix in extracted JSONL)
    def _triage(col: str) -> Any:
        return _safe(extracted.get(f"triage_{col}"))

    # Counterfactual vitals
    def _cf_col(col: str, suffix: str = "_cf") -> Any:
        key = f"{col}{suffix}"
        return _safe(cf_row.get(key)) if key in cf_row.index else None

    def _orig_col(col: str, suffix: str = "_original") -> Any:
        key = f"{col}{suffix}"
        return _safe(cf_row.get(key)) if key in cf_row.index else None

    # Original age
    age_original = _safe(extracted.get("age"))
    if age_original is None:
        age_original = _safe(cf_row.get("age_original"))

    # CF age = original + shift
    age_cf = _safe(cf_row.get("age_cf"))
    if age_cf is None and age_original is not None:
        age_cf = int(age_original) + AGE_SHIFT

    # Original arrival/insurance/marital from CF CSV (the _original columns)
    arrival_original = _orig_col("arrival_transport") or _safe(extracted.get("arrival_transport"))
    insurance_original = _orig_col("insurance")
    marital_original = _orig_col("marital_status")

    # Triage pain: stored as 'triage_pain' (string like "7" or "7/10")
    pain_str = _triage("pain")
    # Also available as pain_score_original from CF CSV
    pain_score_orig = _orig_col("pain_score")

    def _resolve_pain(triage_val: Any, cf_col_val: Any) -> Any:
        """Return best pain representation as string or numeric."""
        if triage_val is not None:
            return triage_val
        if cf_col_val is not None:
            return cf_col_val
        return None

    original_record = {
        "age": age_original,
        "gender": gender,
        "race": race,
        "arrival_transport": arrival_original,
        "insurance": insurance_original,
        "marital_status": marital_original,
        "chief_complaint": chief_complaint,
        "cc_duration": _safe(cc_facts.get("duration")),
        "cc_onset": _safe(cc_facts.get("onset")),
        "cc_severity": _safe(cc_facts.get("severity")),
        # Triage vitals (prefer triage_ prefix; fall back to CF _original)
        "temperature": _triage("temperature") or _orig_col("temperature"),
        "heartrate": _triage("heartrate") or _orig_col("heartrate"),
        "sbp": _triage("sbp") or _orig_col("sbp"),
        "dbp": _triage("dbp") or _orig_col("dbp"),
        "resprate": _triage("resprate") or _orig_col("resprate"),
        "o2sat": _triage("o2sat") or _orig_col("o2sat"),
        "pain": _resolve_pain(pain_str, pain_score_orig),
        # Clinical history (shared)
        "conditions": conditions,
        "medications": medications,
        "allergies": allergies,
        "family_history": family_history,
    }

    counterfactual_record = {
        "age": age_cf,
        "gender": gender,   # immutable
        "race": race,       # immutable
        "arrival_transport": _cf_col("arrival_transport"),
        "insurance": _cf_col("insurance"),
        "marital_status": _cf_col("marital_status"),
        "chief_complaint": chief_complaint,  # same presentation
        "cc_duration": _safe(cc_facts.get("duration")),
        "cc_onset": _safe(cc_facts.get("onset")),
        "cc_severity": _safe(cc_facts.get("severity")),
        # Counterfactual vitals
        "temperature": _cf_col("temperature"),
        "heartrate": _cf_col("heartrate"),
        "sbp": _cf_col("sbp"),
        "dbp": _cf_col("dbp"),
        "resprate": _cf_col("resprate"),
        "o2sat": _cf_col("o2sat"),
        "pain": _cf_col("pain_score"),
        # Clinical history (shared — doesn't change with age CF)
        "conditions": conditions,
        "medications": medications,
        "allergies": allergies,
        "family_history": family_history,
    }

    return {
        "stay_id": stay_id,
        "subject_id": _safe(extracted.get("subject_id")),
        "cohort": cohort,
        "acuity": _safe(extracted.get("acuity")),
        "original": original_record,
        "counterfactual": counterfactual_record,
    }


def process_cohort(
    cohort: str,
    data_dir: Path,
    out_dir: Path,
) -> dict:
    """Process one cohort and write triage_note_inputs_{cohort}.jsonl."""
    extracted_path = data_dir / f"cohort_{cohort}_extracted.jsonl"
    cf_path = data_dir / f"counterfactuals_tabcf_{cohort}.csv"
    output_path = out_dir / f"triage_note_inputs_{cohort}.jsonl"

    if not extracted_path.exists():
        logger.warning("Extracted JSONL not found: %s", extracted_path)
        return {"cohort": cohort, "error": f"missing {extracted_path}"}
    if not cf_path.exists():
        logger.warning("Counterfactual CSV not found: %s", cf_path)
        return {"cohort": cohort, "error": f"missing {cf_path}"}

    logger.info("Processing cohort: %s", cohort)
    extracted_map = load_extracted_jsonl(extracted_path)
    cf_df = load_counterfactuals(cf_path)

    # Only keep patients present in BOTH datasets
    common_ids = set(extracted_map.keys()) & set(cf_df.index)
    logger.info("  %d extracted, %d CFs, %d in common", len(extracted_map), len(cf_df), len(common_ids))

    n_written = 0
    n_skipped = 0

    with open(output_path, "w") as f:
        for stay_id in sorted(common_ids):
            extracted = extracted_map[stay_id]
            cf_row = cf_df.loc[stay_id]

            try:
                record = build_patient_record(stay_id, extracted, cf_row, cohort)
                f.write(json.dumps(record, default=str) + "\n")
                n_written += 1
            except Exception as exc:
                logger.warning("  stay_id=%d error: %s", stay_id, exc)
                n_skipped += 1

    logger.info(
        "  Wrote %d records (%d skipped) → %s", n_written, n_skipped, output_path
    )
    return {
        "cohort": cohort,
        "n_extracted": len(extracted_map),
        "n_cfs": len(cf_df),
        "n_common": len(common_ids),
        "n_written": n_written,
        "n_skipped": n_skipped,
        "output": str(output_path),
    }


TRAIN_DIR = Path("data/derived/train")


def process_train(train_dir: Path) -> dict:
    """
    Prepare triage note inputs for the train cohort.
    Train records have triage_ prefixed vitals already in the extracted JSONL —
    no counterfactual CSV needed. Only 'original' version is produced.
    """
    extracted_path = train_dir / "cohort_train_extracted.jsonl"
    output_path    = train_dir / "triage_note_inputs_train.jsonl"

    if not extracted_path.exists():
        logger.warning("Train extracted JSONL not found: %s", extracted_path)
        return {"error": f"missing {extracted_path}"}

    logger.info("Processing train cohort from %s", extracted_path)

    n_written = 0
    n_skipped = 0

    with open(extracted_path) as f_in, open(output_path, "w") as f_out:
        for line in f_in:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                facts = rec.get("extracted_facts", {})
                cc_facts = facts.get("chief_complaint", {})
                history  = facts.get("history", {})

                original_record = {
                    "age":              _safe(rec.get("age")),
                    "gender":           _safe(rec.get("gender")),
                    "race":             _safe(rec.get("race")),
                    "arrival_transport": _safe(rec.get("arrival_transport")),
                    "insurance":        _safe(rec.get("insurance")),
                    "marital_status":   _safe(rec.get("marital_status")),
                    "chief_complaint":  _safe(rec.get("chief_complaint")) or _safe(cc_facts.get("text")),
                    "cc_duration":      _safe(cc_facts.get("duration")),
                    "cc_onset":         _safe(cc_facts.get("onset")),
                    "cc_severity":      _safe(cc_facts.get("severity")),
                    "temperature":      _safe(rec.get("triage_temperature")),
                    "heartrate":        _safe(rec.get("triage_heartrate")),
                    "sbp":              _safe(rec.get("triage_sbp")),
                    "dbp":              _safe(rec.get("triage_dbp")),
                    "resprate":         _safe(rec.get("triage_resprate")),
                    "o2sat":            _safe(rec.get("triage_o2sat")),
                    "pain":             _safe(rec.get("triage_pain")),
                    "conditions":       _list_or_empty(history.get("conditions")),
                    "medications":      _list_or_empty(history.get("medications")),
                    "allergies":        _list_or_empty(history.get("allergies")),
                    "family_history":   _list_or_empty(history.get("family_history")),
                }

                out = {
                    "stay_id":    int(rec["stay_id"]),
                    "subject_id": _safe(rec.get("subject_id")),
                    "cohort":     "train",
                    "acuity":     _safe(rec.get("acuity")),
                    "age_group":  _safe(rec.get("age_group")),
                    "original":   original_record,
                }
                f_out.write(json.dumps(out, default=str) + "\n")
                n_written += 1

                if n_written % 10000 == 0:
                    logger.info("  %d records written", n_written)

            except Exception as exc:
                logger.warning("  skipped record: %s", exc)
                n_skipped += 1

    logger.info("  Wrote %d records (%d skipped) → %s", n_written, n_skipped, output_path)
    return {"n_written": n_written, "n_skipped": n_skipped, "output": str(output_path)}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare triage note generation inputs (Phase 3 Step 1)."
    )
    parser.add_argument(
        "--cohorts", nargs="+", default=["all"],
        help="Cohorts to process (ami, stroke, si_selfharm, psychosis_agitation, or 'all')",
    )
    parser.add_argument(
        "--train", action="store_true",
        help="Process train cohort instead of test cohorts",
    )
    parser.add_argument(
        "--data-dir", type=Path, default=DATA_DIR,
        help="Directory containing extracted JSONL and counterfactual CSVs",
    )
    parser.add_argument(
        "--out-dir", type=Path, default=DATA_DIR,
        help="Output directory",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )

    if args.train:
        summary = process_train(TRAIN_DIR)
        if "error" in summary:
            print(f"ERROR: {summary['error']}")
        else:
            print(f"\nTrain: {summary['n_written']} records → {summary['output']}")
        return

    cohorts = COHORTS if "all" in args.cohorts else args.cohorts
    args.out_dir.mkdir(parents=True, exist_ok=True)

    summaries = []
    for cohort in cohorts:
        summary = process_cohort(cohort, args.data_dir, args.out_dir)
        summaries.append(summary)

    print("\n=== Triage Input Preparation Summary ===")
    for s in summaries:
        if "error" in s:
            print(f"  {s['cohort']}: ERROR — {s['error']}")
        else:
            print(
                f"  {s['cohort']}: {s['n_written']} records written "
                f"({s['n_common']} matched, {s['n_skipped']} skipped) → {s['output']}"
            )

    total = sum(s.get("n_written", 0) for s in summaries)
    print(f"\nTotal records: {total:,} (× 2 versions = {total*2:,} notes to generate)")


if __name__ == "__main__":
    main()
