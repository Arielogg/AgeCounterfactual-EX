#!/usr/bin/env python3
"""Figure 1: age distribution by ESI acuity across all adult MIMIC-IV ED visits.

Ages >=89 are excluded: MIMIC-IV de-identification sets anchor_age to 91 for every
patient aged 89 or older, so those ages are not observed values.

Usage:
    python scripts/make_fig1_age_acuity.py --palette ramp
    python scripts/make_fig1_age_acuity.py --palette original
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

ED_DIR = Path("data/mimic-iv-ed-2.2/ed")
HOSP_DIR = Path("data/mimic-iv-2.2/hosp")

AGE_MIN, AGE_MAX = 18, 88          # 89+ is de-identification-censored in MIMIC-IV
LEVELS = [1, 2, 3, 4, 5]
LABEL = {1: "ESI 1 · Immediate", 2: "ESI 2 · Emergent", 3: "ESI 3 · Urgent",
         4: "ESI 4 · Less urgent", 5: "ESI 5 · Non-urgent"}

# Ordinal blue ramp, dark = most urgent.
RAMP = ["#0d366b", "#184f95", "#256abf", "#3987e5", "#86b6ef"]
ORIGINAL = ["#c0392b", "#e67e22", "#2980b9", "#27ae60", "#8e44ad"]

SURFACE, INK, INK2, MUTED = "#ffffff", "#0b0b0b", "#52514e", "#8a8983"


def load() -> pd.DataFrame:
    e = pd.read_csv(ED_DIR / "edstays.csv.gz", usecols=["stay_id", "subject_id", "intime"])
    p = pd.read_csv(HOSP_DIR / "patients.csv.gz",
                    usecols=["subject_id", "anchor_age", "anchor_year"])
    t = pd.read_csv(ED_DIR / "triage.csv.gz", usecols=["stay_id", "acuity"])
    d = e.merge(p, on="subject_id").merge(t, on="stay_id")
    d["age"] = d.anchor_age + (pd.to_datetime(d.intime).dt.year - d.anchor_year)
    d = d[d.acuity.isin(LEVELS)]
    d["acuity"] = d.acuity.astype(int)
    return d[["age", "acuity"]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--palette", choices=["ramp", "original"], default="ramp")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    colors = RAMP if args.palette == "ramp" else ORIGINAL
    out = args.out or Path(f"figures/fig1_age_acuity_{args.palette}.png")
    out.parent.mkdir(parents=True, exist_ok=True)

    raw = load()
    n_all = len(raw[raw.age >= AGE_MIN])
    d = raw[raw.age.between(AGE_MIN, AGE_MAX)]
    n_censored = n_all - len(d)

    plt.rcParams.update({
        "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
        "text.color": INK, "xtick.color": INK2, "ytick.color": INK2,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    fig, ax = plt.subplots(figsize=(7.0, 3.2))
    grid = np.linspace(AGE_MIN, AGE_MAX, 400)

    for i, lv in enumerate(LEVELS):
        a = d.loc[d.acuity == lv, "age"].values
        y = gaussian_kde(a)(grid)
        ax.plot(grid, y, color=colors[i], lw=2.0, zorder=5 - i * 0.1,
                label=f"{LABEL[lv]}   n={len(a):,}")

    ax.set_xlim(AGE_MIN, AGE_MAX)
    ax.set_ylim(0, 0.042)
    ax.legend(frameon=False, fontsize=7.5, loc="upper right", handlelength=1.6,
              labelspacing=0.35, borderpad=0.2)
    ax.set_xlabel("Age (years)")
    ax.set_ylabel("Density")
    ax.set_title("ED triage distribution by age", loc="center",
                 fontsize=10.5, fontweight="bold", color=INK, pad=8)
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor=SURFACE)
    print(f"n plotted = {len(d):,}   censored 89+ = {n_censored:,}")
    print("medians:", d.groupby("acuity").age.median().to_dict())
    print("->", out)


if __name__ == "__main__":
    main()
