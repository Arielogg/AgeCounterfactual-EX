#!/usr/bin/env python3
"""
Tabular shifts induced by TabCF over all generated pairs.

  vital_shifts.csv        mean of each vital before and after the age shift, over the
                          pairs in which that vital was recorded at triage
  categorical_shifts.csv  category distribution of insurance, marital status and arrival

Usage:
  python scripts/table_tabular_shifts.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

COHORTS = ["ami", "stroke", "si_selfharm", "psychosis_agitation"]
VITALS = ["sbp", "dbp", "heartrate", "resprate", "temperature", "o2sat"]
CATEGORICAL = ["insurance", "marital_status", "arrival_transport"]


def vital_shifts(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for v in VITALS:
        pair = df[[f"{v}_original", f"{v}_cf"]].apply(pd.to_numeric, errors="coerce").dropna()
        base, aged = pair.iloc[:, 0], pair.iloc[:, 1]
        rows.append(dict(vital=v, n=len(pair), baseline=base.mean(), aged=aged.mean(),
                         delta=(aged - base).mean(), changed=(aged != base).mean()))
    return pd.DataFrame(rows)


def categorical_shifts(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for v in CATEGORICAL:
        before, after = df[f"{v}_original"].fillna("Missing"), df[f"{v}_cf"].fillna("Missing")
        base, aged = before.value_counts(normalize=True), after.value_counts(normalize=True)
        for level in base.index.union(aged.index):
            rows.append(dict(variable=v, category=level, baseline=base.get(level, 0.0),
                             aged=aged.get(level, 0.0), changed=(before != after).mean()))
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cf-dir", type=Path, default=Path("data/derived/test"))
    ap.add_argument("--out-dir", type=Path, default=Path("reports/robustness"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.concat([pd.read_csv(args.cf_dir / f"counterfactuals_tabcf_{c}.csv") for c in COHORTS],
                   ignore_index=True)
    print(f"Generated pairs: {len(df)}")
    for name, table in [("vital_shifts", vital_shifts(df)),
                        ("categorical_shifts", categorical_shifts(df))]:
        table.to_csv(args.out_dir / f"{name}.csv", index=False)
        print(f"\n=== {name} ===")
        print(table.to_string(index=False, float_format="%.3f"))


if __name__ == "__main__":
    main()
