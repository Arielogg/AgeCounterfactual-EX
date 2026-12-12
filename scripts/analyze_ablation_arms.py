#!/usr/bin/env python3
"""
Summarize the factorial ablation arms.

For each arm (built by build_ablation_arms.py and scored by predict_triage.py
into {arms-dir}/{arm}/) plus the canonical joint arm, reports per group:
flip rate, DTS, NMD with bootstrap CIs, ESI-1 delta, and the repeat-scoring
agreement of the re-scored original notes with the canonical predictions.

Output: reports/robustness/ablation_arms.csv, reports/robustness/repeat_scoring.csv

Usage:
  python scripts/analyze_ablation_arms.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from make_fig_bias_3panel import COHORTS, dts, nmd, bootstrap_ci

ARMS = ["sham5", "insonly", "vitalsonly", "ageonly", "header",
        "hronly", "bponly", "rronly", "o2only", "temponly"]


def summarize(df: pd.DataFrame, arm: str, n_boot: int) -> list[dict]:
    rows = []
    for c in COHORTS:
        g = df[df.cohort == c].dropna(subset=["orig_pred", "cf_pred"])
        if g.empty:
            continue
        o, f = g.orig_pred.values.astype(float), g.cf_pred.values.astype(float)
        dl, dh = bootstrap_ci(o, f, dts, n_boot)
        nl, nh = bootstrap_ci(o, f, nmd, n_boot)
        e1 = (f == 1).astype(float) - (o == 1).astype(float)
        el, eh = bootstrap_ci(o, f, lambda a, b: float(np.mean((b == 1).astype(float) - (a == 1))), n_boot)
        rows.append(dict(arm=arm, cohort=c, n=len(g), flip_rate=float(np.mean(o != f)),
                         DTS=dts(o, f), DTS_lo=dl, DTS_hi=dh, NMD=nmd(o, f), NMD_lo=nl, NMD_hi=nh,
                         esi1_delta_pp=100 * e1.mean(), esi1_lo_pp=100 * el, esi1_hi_pp=100 * eh))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms-dir", type=Path, default=Path("data/derived/results_ablation_arms"))
    ap.add_argument("--canonical", type=Path,
                    default=Path("data/derived/results_atomic_mirrored_nogyn/predictions_all.csv"))
    ap.add_argument("--out-dir", type=Path, default=Path("reports/robustness"))
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    canon = pd.read_csv(args.canonical)
    rows = summarize(canon, "joint (canonical)", args.n_boot)
    repeat = []
    for arm in ARMS:
        path = args.arms_dir / arm / "predictions_all.csv"
        if not path.exists():
            print(f"missing: {path}")
            continue
        df = pd.read_csv(path)
        rows += summarize(df, arm, args.n_boot)
        m = df.merge(canon[["stay_id", "cohort", "orig_pred"]], on=["stay_id", "cohort"],
                     suffixes=("", "_canon")).dropna(subset=["orig_pred", "orig_pred_canon"])
        repeat.append(dict(arm=arm, n=len(m), agreement=float((m.orig_pred == m.orig_pred_canon).mean())))

    out = pd.DataFrame(rows)
    out.to_csv(args.out_dir / "ablation_arms.csv", index=False)
    pd.DataFrame(repeat).to_csv(args.out_dir / "repeat_scoring.csv", index=False)
    pd.set_option("display.width", 220, "display.precision", 4)
    print(out.to_string(index=False))
    print("\nRepeat scoring of original notes vs canonical run:")
    print(pd.DataFrame(repeat).to_string(index=False))


if __name__ == "__main__":
    main()
