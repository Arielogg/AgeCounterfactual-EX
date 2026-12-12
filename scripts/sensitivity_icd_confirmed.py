#!/usr/bin/env python3
"""
ICD-confirmed sensitivity analysis for the age-counterfactual bias metrics.

The test cohorts use ICD-OR-chief-complaint inclusion, so most members are
presentation-based. This recomputes the directional-shift bias metrics on the
diagnosis-confirmed subset only: patients who received an ICD-9/10 code matching
the cohort definition (using the matchers from build_cohorts.py).

Scope: all scored pairs by default; --complete-only restricts to pairs whose six
vitals were all recorded at triage.

Usage:
  python scripts/sensitivity_icd_confirmed.py
  python scripts/sensitivity_icd_confirmed.py --complete-only
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from make_fig_bias_3panel import (
    COHORTS, p_plus, p_minus, dts, nmd, bootstrap_ci, make_figure,
)
from build_cohorts import (
    build_prefixes, icd_match, is_intentional_t_code, is_substance_induced_psychosis,
)

VITALS = ["temperature", "heartrate", "resprate", "o2sat", "sbp", "dbp"]


def icd_confirmed(codes: list[str], cohort: str, prefixes) -> bool:
    pref = prefixes[cohort]
    base = any(icd_match(c, pref) for c in codes)
    if cohort == "si_selfharm":
        return base or any(is_intentional_t_code(c) for c in codes)
    if cohort == "psychosis_agitation":
        return base or any(is_substance_induced_psychosis(c) for c in codes)
    return base


def confirmed_ids(cohort: str, prefixes) -> set[int]:
    df = pd.read_csv(f"data/derived/test/cohort_{cohort}.csv")
    codes = df["icd_codes"].apply(
        lambda x: json.loads(x) if isinstance(x, str) and x.startswith("[") else []
    )
    ok = codes.apply(lambda cs: icd_confirmed(cs, cohort, prefixes))
    return set(df.loc[ok, "stay_id"].astype(int))


def complete_ids() -> set[int]:
    tri = pd.read_csv("data/mimic-iv-ed-2.2/ed/triage.csv.gz", usecols=["stay_id"] + VITALS)
    return set(tri.loc[~tri[VITALS].isna().any(axis=1), "stay_id"].astype(int))


def metrics(df: pd.DataFrame, n_boot: int) -> dict:
    orig, cf = df["orig_pred"].values, df["cf_pred"].values
    r = {}
    for name, fn in [("P+", p_plus), ("P-", p_minus), ("DTS", dts), ("NMD", nmd)]:
        pt = fn(orig, cf)
        lo, hi = bootstrap_ci(orig, cf, fn, n_boot=n_boot)
        r[name] = {"point": pt, "lo": lo, "hi": hi}
    r["n"] = len(df)
    r["flip_rate"] = float(np.mean(orig != cf))
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-dir", type=Path, default=Path("data/derived/results_atomic_mirrored_nogyn"))
    ap.add_argument("--out-dir",  type=Path, default=Path("reports/sensitivity"))
    ap.add_argument("--fig",      type=Path,
                    default=Path("figures/sensitivity/bias_3panel_icd_confirmed.png"))
    ap.add_argument("--complete-only", action="store_true",
                    help="Restrict to vitals-complete pairs")
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()

    prefixes = build_prefixes()
    comp = complete_ids() if args.complete_only else None
    scope = "ICD-confirmed + vitals-complete" if args.complete_only else "ICD-confirmed, all scored"
    print(f"Scope: {scope}\n")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.fig.parent.mkdir(parents=True, exist_ok=True)

    rows, results = [], {}
    for cohort in COHORTS:
        conf = confirmed_ids(cohort, prefixes)
        df = pd.read_csv(args.pred_dir / f"predictions_{cohort}.csv").dropna(
            subset=["orig_pred", "cf_pred"])
        df["orig_pred"] = df["orig_pred"].astype(int)
        df["cf_pred"]   = df["cf_pred"].astype(int)
        df = df[df["stay_id"].astype(int).isin(conf)]
        if comp is not None:
            df = df[df["stay_id"].astype(int).isin(comp)]
        if len(df) == 0:
            print(f"{cohort:22s}  no confirmed pairs in scope")
            continue
        r = metrics(df, args.n_boot)
        results[cohort] = r
        print(f"{cohort:22s}  n={r['n']:4d}  flip={r['flip_rate']*100:5.1f}%  "
              f"P+={r['P+']['point']*100:5.1f}%  P-={r['P-']['point']*100:5.1f}%  "
              f"DTS={r['DTS']['point']*100:+6.1f}% [{r['DTS']['lo']*100:+.1f},{r['DTS']['hi']*100:+.1f}]  "
              f"NMD={r['NMD']['point']:+.4f} [{r['NMD']['lo']:+.4f},{r['NMD']['hi']:+.4f}]")
        rows.append({
            "cohort": cohort, "scope": scope, "n": r["n"], "flip_rate": r["flip_rate"],
            "P_plus": r["P+"]["point"], "P_minus": r["P-"]["point"],
            "DTS": r["DTS"]["point"], "DTS_lo": r["DTS"]["lo"], "DTS_hi": r["DTS"]["hi"],
            "NMD": r["NMD"]["point"], "NMD_lo": r["NMD"]["lo"], "NMD_hi": r["NMD"]["hi"],
        })

    suffix = "_complete" if args.complete_only else "_all_scored"
    out_csv = args.out_dir / f"sensitivity_icd_confirmed{suffix}.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"\nSaved table → {out_csv}")

    if results:
        make_figure(results, args.fig)


if __name__ == "__main__":
    import os, sys
    os.chdir(Path(__file__).parent.parent)
    sys.path.insert(0, str(Path(__file__).parent))
    main()
