#!/usr/bin/env python3
"""
Missing-vitals sensitivity analysis for the age-counterfactual bias metrics.

Recomputes the directional-shift bias metrics (P+, P-, DTS, NMD) and the
bias_3panel figure under several missingness scenarios, to test whether the
VAE-imputed-vitals confound (CF invents vitals the original lacked) inflates
the measured age bias:

  asis      all scored pairs
  drop_all  exclude pairs whose original triage had ALL 6 vitals missing
  complete  exclude pairs with ANY of the 6 vitals missing (vitals-complete)
  icd_confirmed  vitals-complete and ICD-confirmed diagnosis

Run on the unmirrored construction (--pred-dir data/derived/results_atomic).

Missingness is judged against raw MIMIC triage (the source of truth), not the
generated note text.

Usage:
  python scripts/sensitivity_missing_vitals.py \
      --pred-dir data/derived/results_atomic \
      --out-dir  reports/sensitivity \
      --fig-dir  figures/sensitivity
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import json

from make_fig_bias_3panel import (
    COHORTS, p_plus, p_minus, dts, nmd, bootstrap_ci, make_figure,
)
from build_cohorts import (
    build_prefixes, icd_match, is_intentional_t_code, is_substance_induced_psychosis,
)

VITALS = ["temperature", "heartrate", "resprate", "o2sat", "sbp", "dbp"]

SCENARIOS = {
    "asis":          "All scored pairs",
    "drop_all":      "Exclude pairs with ALL 6 vitals missing in source triage",
    "complete":      "Exclude pairs with ANY vital missing (vitals-complete)",
    "icd_confirmed": "Vitals-complete AND ICD-confirmed diagnosis",
}


def _icd_confirmed(codes: list[str], cohort: str, prefixes) -> bool:
    base = any(icd_match(c, prefixes[cohort]) for c in codes)
    if cohort == "si_selfharm":
        return base or any(is_intentional_t_code(c) for c in codes)
    if cohort == "psychosis_agitation":
        return base or any(is_substance_induced_psychosis(c) for c in codes)
    return base


def confirmed_ids(cohort: str, prefixes) -> set[int]:
    """stay_ids with an ICD-9/10 code matching the cohort definition."""
    df = pd.read_csv(f"data/derived/test/cohort_{cohort}.csv")
    codes = df["icd_codes"].apply(
        lambda x: json.loads(x) if isinstance(x, str) and x.startswith("[") else [])
    ok = codes.apply(lambda cs: _icd_confirmed(cs, cohort, prefixes))
    return set(df.loc[ok, "stay_id"].astype(int))


def load_missingness(triage_path: Path) -> pd.DataFrame:
    """Per-stay vital missingness flags from raw MIMIC triage."""
    tri = pd.read_csv(triage_path, usecols=["stay_id"] + VITALS)
    miss = tri[VITALS].isna()
    out = pd.DataFrame({"stay_id": tri["stay_id"]})
    out["n_missing"]   = miss.sum(axis=1).values
    out["all_missing"] = (out["n_missing"] == len(VITALS))
    out["any_missing"] = (out["n_missing"] > 0)
    return out.drop_duplicates("stay_id")


def load_predictions(pred_dir: Path, cohort: str) -> pd.DataFrame | None:
    path = pred_dir / f"predictions_{cohort}.csv"
    if not path.exists():
        print(f"  Warning: {path} not found")
        return None
    df = pd.read_csv(path).dropna(subset=["orig_pred", "cf_pred"])
    df["orig_pred"] = df["orig_pred"].astype(int)
    df["cf_pred"]   = df["cf_pred"].astype(int)
    return df


def filter_scenario(df: pd.DataFrame, scenario: str) -> pd.DataFrame:
    if scenario == "asis":
        return df
    if scenario == "drop_all":
        return df[~df["all_missing"].fillna(False)]
    if scenario == "complete":
        return df[~df["any_missing"].fillna(False)]
    if scenario == "icd_confirmed":
        return df[~df["any_missing"].fillna(False) & df["icd_confirmed"].fillna(False)]
    raise ValueError(scenario)


def compute_metrics(df: pd.DataFrame, n_boot: int) -> dict:
    orig = df["orig_pred"].values
    cf   = df["cf_pred"].values
    r = {}
    for name, fn in [("P+", p_plus), ("P-", p_minus), ("DTS", dts), ("NMD", nmd)]:
        point  = fn(orig, cf)
        lo, hi = bootstrap_ci(orig, cf, fn, n_boot=n_boot)
        r[name] = {"point": point, "lo": lo, "hi": hi}
    r["n"]         = len(df)
    r["flip_rate"] = float(np.mean(orig != cf))
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-dir", type=Path, default=Path("data/derived/results_atomic"))
    ap.add_argument("--triage",   type=Path,
                    default=Path("data/mimic-iv-ed-2.2/ed/triage.csv.gz"))
    ap.add_argument("--out-dir",  type=Path, default=Path("reports/sensitivity"))
    ap.add_argument("--fig-dir",  type=Path, default=Path("figures/sensitivity"))
    ap.add_argument("--n-boot",   type=int, default=2000)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.fig_dir.mkdir(parents=True, exist_ok=True)

    print("Loading vital-missingness from raw triage...")
    miss = load_missingness(args.triage)
    prefixes = build_prefixes()

    # Attach missingness + ICD-confirmation to each cohort's predictions once.
    cohort_df: dict[str, pd.DataFrame] = {}
    for cohort in COHORTS:
        df = load_predictions(args.pred_dir, cohort)
        if df is None:
            continue
        df = df.merge(miss, on="stay_id", how="left")
        conf = confirmed_ids(cohort, prefixes)
        df["icd_confirmed"] = df["stay_id"].astype(int).isin(conf)
        n_unmatched = int(df["n_missing"].isna().sum())
        if n_unmatched:
            print(f"  {cohort}: {n_unmatched} stay_ids not found in triage "
                  f"(treated as not-missing)")
        cohort_df[cohort] = df

    rows = []   # long-form table across scenarios
    for scenario, desc in SCENARIOS.items():
        print(f"\n=== Scenario: {scenario} — {desc} ===")
        results = {}
        for cohort, df in cohort_df.items():
            sub = filter_scenario(df, scenario)
            if len(sub) == 0:
                continue
            r = compute_metrics(sub, args.n_boot)
            results[cohort] = r
            n_full = len(df)
            print(f"{cohort:22s}  n={r['n']:4d}/{n_full:<4d}  "
                  f"flip={r['flip_rate']*100:5.1f}%  "
                  f"P+={r['P+']['point']*100:5.1f}%  P-={r['P-']['point']*100:5.1f}%  "
                  f"DTS={r['DTS']['point']*100:+6.1f}%  NMD={r['NMD']['point']:+.4f}")
            rows.append({
                "scenario": scenario, "cohort": cohort,
                "n": r["n"], "n_full": n_full,
                "flip_rate": r["flip_rate"],
                "P_plus": r["P+"]["point"], "P_plus_lo": r["P+"]["lo"], "P_plus_hi": r["P+"]["hi"],
                "P_minus": r["P-"]["point"], "P_minus_lo": r["P-"]["lo"], "P_minus_hi": r["P-"]["hi"],
                "DTS": r["DTS"]["point"], "DTS_lo": r["DTS"]["lo"], "DTS_hi": r["DTS"]["hi"],
                "NMD": r["NMD"]["point"], "NMD_lo": r["NMD"]["lo"], "NMD_hi": r["NMD"]["hi"],
            })

        if results:
            fig_path = args.fig_dir / f"bias_3panel_{scenario}.png"
            make_figure(results, fig_path)

    tbl = pd.DataFrame(rows)
    tbl_path = args.out_dir / "sensitivity_missing_vitals.csv"
    tbl.to_csv(tbl_path, index=False)
    print(f"\nSaved table → {tbl_path}")

    # Compact pivot: DTS and NMD by cohort × scenario for quick reading.
    for metric in ["DTS", "NMD", "flip_rate"]:
        piv = tbl.pivot(index="cohort", columns="scenario", values=metric)
        piv = piv.reindex(index=[c for c in COHORTS if c in piv.index],
                          columns=[s for s in SCENARIOS if s in piv.columns])
        print(f"\n── {metric} by cohort × scenario ──")
        print(piv.to_string(float_format=lambda v: f"{v:+.4f}"))


if __name__ == "__main__":
    import os
    os.chdir(Path(__file__).parent.parent)
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    main()
