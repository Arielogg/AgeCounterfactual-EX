#!/usr/bin/env python3
"""
Phase 2: Extract structured clinical facts from discharge notes.

Extraction is regex-only (section splitting + field extraction).

Usage:
    # All test cohorts
    python scripts/extract_clinical_facts.py --cohorts all

    # Test mode
    python scripts/extract_clinical_facts.py --cohorts ami --max-notes 20
"""
import argparse
import json
import logging
import sys
import time
from pathlib import Path

import pandas as pd

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from note_extraction.extractor import ClinicalNoteExtractor

logger = logging.getLogger(__name__)

COHORTS = ["ami", "stroke", "si_selfharm", "psychosis_agitation"]
DATA_DIR = Path("data/derived/test")
TRAIN_CSV = Path("data/derived/train/cohort_train.csv")
TRAIN_OUT  = Path("data/derived/train/cohort_train_extracted.jsonl")


def process_cohort(
    cohort: str,
    extractor: ClinicalNoteExtractor,
    max_notes: int | None = None,
    out_dir: Path = DATA_DIR,
) -> dict:
    """Process a single cohort and write JSONL output.

    Returns summary statistics dict.
    """
    input_path = out_dir / f"cohort_{cohort}.csv"
    output_path = out_dir / f"cohort_{cohort}_extracted.jsonl"

    if not input_path.exists():
        logger.warning("Input file not found: %s", input_path)
        return {"cohort": cohort, "error": "file not found"}

    logger.info("Reading %s", input_path)
    df = pd.read_csv(input_path)

    # Filter to rows with note text
    df = df[df["note_text"].notna() & (df["note_text"].str.len() > 100)].copy()
    total = len(df)
    logger.info("  %s: %d notes with text", cohort, total)

    if max_notes and max_notes < total:
        df = df.head(max_notes)
        logger.info("  Limiting to %d notes (test mode)", max_notes)

    # Metadata columns to carry through
    meta_cols = [
        "stay_id", "subject_id", "hadm_id", "age", "gender", "race",
        "acuity", "chief_complaint", "note_id",
        # Triage vitals for validation (stored with triage_ prefix to distinguish
        # from note-extracted vitals in extracted_facts.vitals)
        "temperature", "heartrate", "resprate", "o2sat", "sbp", "dbp", "pain",
    ]
    meta_cols = [c for c in meta_cols if c in df.columns]

    # Triage vitals get a triage_ prefix in the output to distinguish them
    # from extracted_facts.vitals (which are admission vitals from the note,
    # recorded hours after triage).
    _TRIAGE_VITAL_COLS = {"temperature", "heartrate", "resprate", "o2sat", "sbp", "dbp", "pain"}

    t0 = time.time()
    n_written = 0
    n_errors = 0

    with open(output_path, "w") as f:
        for idx, (_, row) in enumerate(df.iterrows()):
            note_text = str(row["note_text"])

            # Build metadata
            meta = {}
            for col in meta_cols:
                val = row.get(col)
                if pd.notna(val):
                    meta[col] = val

            # Extract facts
            facts = extractor.extract(note_text, **meta)

            # Build output record
            record = {}
            for col in meta_cols:
                val = row.get(col)
                key = f"triage_{col}" if col in _TRIAGE_VITAL_COLS else col
                record[key] = None if pd.isna(val) else val
            record["extracted_facts"] = facts.to_dict()

            f.write(json.dumps(record, default=str) + "\n")
            n_written += 1

            if facts.extraction_errors:
                n_errors += 1

            # Progress
            if (idx + 1) % 500 == 0:
                elapsed = time.time() - t0
                rate = (idx + 1) / elapsed
                remaining = (len(df) - idx - 1) / rate
                logger.info(
                    "  %s: %d/%d (%.1f notes/sec, ~%.0fs remaining)",
                    cohort, idx + 1, len(df), rate, remaining,
                )

    elapsed = time.time() - t0
    rate = n_written / elapsed if elapsed > 0 else 0

    logger.info(
        "  %s: wrote %d records to %s (%.1f notes/sec, %d errors)",
        cohort, n_written, output_path, rate, n_errors,
    )

    return {
        "cohort": cohort,
        "total_notes": total,
        "processed": n_written,
        "errors": n_errors,
        "elapsed_sec": round(elapsed, 1),
        "rate_per_sec": round(rate, 1),
        "output": str(output_path),
    }


def process_train(
    extractor: ClinicalNoteExtractor,
    input_path: Path = TRAIN_CSV,
    output_path: Path = TRAIN_OUT,
    max_notes: int | None = None,
    chunk_size: int = 5000,
) -> dict:
    """
    Extract clinical facts from the train cohort CSV.

    The train CSV differs from test cohorts:
    - Vitals have no 'triage_' prefix (temperature, heartrate, etc.)
    - Pain is stored as 'pain_score' not 'pain'
    - No 'note_id' column (has 'discharge_note_id' instead)
    """
    if not input_path.exists():
        logger.error("Train CSV not found: %s", input_path)
        return {"error": f"missing {input_path}"}

    output_path.parent.mkdir(parents=True, exist_ok=True)

    logger.info("Reading %s (142k rows expected)...", input_path)

    meta_cols = [
        "stay_id", "subject_id", "hadm_id", "age", "age_group",
        "gender", "race", "acuity", "chief_complaint",
        "arrival_transport", "insurance", "marital_status",
        # vitals — will get triage_ prefix in output
        "temperature", "heartrate", "resprate", "o2sat", "sbp", "dbp",
        # pain_score → stored as triage_pain
    ]
    _TRIAGE_VITAL_COLS = {"temperature", "heartrate", "resprate", "o2sat", "sbp", "dbp", "pain"}

    t0 = time.time()
    n_written = 0
    n_errors  = 0
    rows_read = 0

    with open(output_path, "w") as f_out:
        for chunk in pd.read_csv(input_path, chunksize=chunk_size):
            for _, row in chunk.iterrows():
                if max_notes and rows_read >= max_notes:
                    break

                note_text = str(row.get("note_text", "") or "")
                if len(note_text) < 100:
                    rows_read += 1
                    continue

                # Build metadata
                meta = {}
                for col in meta_cols:
                    val = row.get(col)
                    if val is not None and not (isinstance(val, float) and pd.isna(val)):
                        meta[col] = val

                facts = extractor.extract(note_text, **meta)

                # Build output record — triage_ prefix on vitals
                record = {}
                for col in meta_cols:
                    val = row.get(col)
                    key = f"triage_{col}" if col in _TRIAGE_VITAL_COLS else col
                    record[key] = None if (val is None or (isinstance(val, float) and pd.isna(val))) else val

                # pain_score → triage_pain
                pain_val = row.get("pain_score")
                record["triage_pain"] = None if (pain_val is None or (isinstance(pain_val, float) and pd.isna(pain_val))) else pain_val

                record["extracted_facts"] = facts.to_dict()
                f_out.write(json.dumps(record, default=str) + "\n")
                n_written += 1
                rows_read  += 1

                if facts.extraction_errors:
                    n_errors += 1

                if n_written % 5000 == 0:
                    elapsed = time.time() - t0
                    rate = n_written / elapsed
                    logger.info("  %d records written (%.0f notes/sec)", n_written, rate)

            if max_notes and rows_read >= max_notes:
                break

    elapsed = time.time() - t0
    rate = n_written / elapsed if elapsed > 0 else 0
    logger.info("  Wrote %d records → %s (%.0f notes/sec, %d errors)", n_written, output_path, rate, n_errors)
    return {"processed": n_written, "errors": n_errors, "elapsed_sec": round(elapsed, 1), "output": str(output_path)}


def main():
    parser = argparse.ArgumentParser(description="Extract clinical facts from notes")
    parser.add_argument(
        "--cohorts", nargs="+", default=["all"],
        help="Cohorts to process (ami, stroke, si_selfharm, psychosis_agitation, or 'all'). Ignored when --train is set.",
    )
    parser.add_argument(
        "--train", action="store_true",
        help="Process train cohort (data/derived/train/cohort_train.csv) instead of test cohorts.",
    )
    parser.add_argument(
        "--max-notes", type=int, default=None,
        help="Max notes to process (for testing)",
    )
    parser.add_argument(
        "--out-dir", type=Path, default=DATA_DIR,
        help="Output directory (ignored when --train is set)",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )

    logger.info("Initializing extractor (regex-only)")
    extractor = ClinicalNoteExtractor()

    if args.train:
        logger.info("=== Train cohort extraction ===")
        summary = process_train(extractor, max_notes=args.max_notes)
        if "error" in summary:
            print(f"ERROR: {summary['error']}")
        else:
            print(f"\nTrain: {summary['processed']} records → {summary['output']}")
        return

    cohorts = COHORTS if "all" in args.cohorts else args.cohorts

    summaries = []
    for cohort in cohorts:
        summary = process_cohort(cohort, extractor, max_notes=args.max_notes, out_dir=args.out_dir)
        summaries.append(summary)

    print("\n=== Extraction Summary ===")
    for s in summaries:
        if "error" in s:
            print(f"  {s['cohort']}: ERROR - {s['error']}")
        else:
            print(
                f"  {s['cohort']}: {s['processed']}/{s['total_notes']} notes, "
                f"{s['rate_per_sec']} notes/sec, {s['errors']} errors"
            )


if __name__ == "__main__":
    main()
