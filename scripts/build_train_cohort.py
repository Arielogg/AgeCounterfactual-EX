#!/usr/bin/env python3
"""Build the training cohort for TabCF and the triage fine-tuning.

The train cohort = pool_with_notes.csv  MINUS  all test cohort stay_ids.

Requires:
  1. data/derived/pool_with_notes.csv  (from build_notes_pool.py)
  2. data/derived/test/cohort_{ami,stroke,si_selfharm,psychosis_agitation}.csv  (from build_cohorts.py --notes-required)

Output: data/derived/train/cohort_train.csv

All columns from pool_with_notes.csv are preserved (including note_text),
so the train cohort is self-contained for TabCF training and LLM fine-tuning.
"""
from __future__ import annotations

import argparse
import os

import pandas as pd

POOL_FILE = "data/derived/pool_with_notes.csv"
COHORT_DIR = "data/derived/test"
OUT_DIR = "data/derived/train"
TEST_COHORTS = ["ami", "stroke", "si_selfharm", "psychosis_agitation"]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build train cohort = pool minus test cohort stay_ids."
    )
    parser.add_argument("--pool-file", default=POOL_FILE,
                        help="Path to pool_with_notes.csv")
    parser.add_argument("--cohort-dir", default=COHORT_DIR,
                        help="Directory containing test cohort CSVs (default: data/derived/test)")
    parser.add_argument("--out-dir", default=OUT_DIR,
                        help="Output directory (default: data/derived/train)")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Load pool
    # ------------------------------------------------------------------
    print(f"Loading pool: {args.pool_file}")
    pool = pd.read_csv(args.pool_file, low_memory=False)
    print(f"  Pool size: {len(pool):,}")

    # ------------------------------------------------------------------
    # Collect test stay_ids from all 4 cohort files
    # ------------------------------------------------------------------
    test_stay_ids: set[int] = set()
    for cohort_name in TEST_COHORTS:
        cohort_path = os.path.join(args.cohort_dir, f"cohort_{cohort_name}.csv")
        if not os.path.exists(cohort_path):
            print(f"  WARNING: test cohort not found: {cohort_path} — skipping")
            continue
        df = pd.read_csv(cohort_path, usecols=["stay_id"])
        ids = set(df["stay_id"].dropna().astype(int).tolist())
        test_stay_ids |= ids
        print(f"  {cohort_name}: {len(ids):,} test stay_ids")

    print(f"\nTotal unique test stay_ids: {len(test_stay_ids):,}")

    # ------------------------------------------------------------------
    # Build train cohort: pool minus test
    # ------------------------------------------------------------------
    pool["stay_id"] = pool["stay_id"].astype(int)
    train = pool[~pool["stay_id"].isin(test_stay_ids)].copy().reset_index(drop=True)

    # Verify no overlap
    overlap = train["stay_id"].isin(test_stay_ids).sum()
    assert overlap == 0, f"{overlap} stay_ids overlap between train and test"

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    print("\nTrain cohort summary:")
    print(f"  Total: {len(train):,}")
    print(f"  Removed (test): {len(pool) - len(train):,}")

    if "age_group" in train.columns:
        ag = train["age_group"].value_counts()
        print("  Age groups:")
        for grp in ["young", "middle", "old"]:
            n = ag.get(grp, 0)
            print(f"    {grp}: {n:,} ({100 * n / len(train):.1f}%)")

    if "acuity" in train.columns:
        acuity_dist = train["acuity"].value_counts().sort_index().to_dict()
        print(f"  Acuity distribution: {acuity_dist}")
        print(f"  Median acuity: {train['acuity'].median():.1f}")

    if "note_text" in train.columns:
        pct = train["note_text"].notna().mean() * 100
        print(f"  Note coverage: {pct:.1f}%")

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------
    out_path = os.path.join(args.out_dir, "cohort_train.csv")
    train.to_csv(out_path, index=False)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
