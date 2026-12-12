#!/usr/bin/env python3
"""
Figure (paper): forest plots of DTS and NMD for the full presentation-based
groups vs. the ICD/diagnosis-confirmed subset, on the missingness-mirrored
counterfactuals (primary analysis).

Two vertically stacked forest plots (2,1,1), sized for a single column in a
double-column layout: DTS on top, NMD on bottom.

Reads:
  reports/sensitivity/sensitivity_mirrored.csv       (scenario == "mirrored")
  reports/sensitivity/sensitivity_icd_confirmed_all_scored.csv

Usage:
  python scripts/make_fig_bias_forest.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

COHORTS = ["ami", "stroke", "si_selfharm", "psychosis_agitation"]
LABELS  = ["AMI", "Stroke", "SI/Self-harm", "Psychosis/Agitation"]

GROUPS = ["broad", "icd"]
GROUP_LABELS = {
    "broad": "Full group (ICD or CC match)",
    "icd":   "ICD-confirmed subset only",
}
GROUP_COLORS = {
    "broad": "#2c7fb8",
    "icd":   "#d95f0e",
}
GROUP_MARKERS = {
    "broad": "o",
    "icd":   "s",
}


def load(mirrored_csv: Path, icd_csv: Path) -> pd.DataFrame:
    broad = pd.read_csv(mirrored_csv)
    broad = broad[broad["scenario"] == "mirrored"].copy()
    broad["group"] = "broad"

    icd = pd.read_csv(icd_csv)
    icd["group"] = "icd"

    cols = ["group", "cohort", "n", "flip_rate", "DTS", "DTS_lo", "DTS_hi",
            "NMD", "NMD_lo", "NMD_hi"]
    return pd.concat([broad[cols], icd[cols]], ignore_index=True)


def forest_panel(ax, df, cohorts, metric, scale, xlabel, title):
    def lookup(group, cohort, col):
        row = df[(df["group"] == group) & (df["cohort"] == cohort)]
        return float(row[col].iloc[0]) if len(row) else np.nan

    row_h = 1.0
    y_positions = {}
    y = 0.0
    yticks, yticklabels = [], []
    for ci, cohort in enumerate(cohorts):
        y0 = y
        for gi, grp in enumerate(GROUPS):
            y_positions[(cohort, grp)] = y
            y -= row_h
        ytick_mid = (y0 + (y + row_h)) / 2
        yticks.append(ytick_mid)
        yticklabels.append(LABELS[COHORTS.index(cohort)])
        y -= row_h * 0.6  # gap between cohorts

    ax.axvline(0, color="black", lw=1.0, zorder=1)

    xspan = None
    for cohort in cohorts:
        for grp in GROUPS:
            hi = lookup(grp, cohort, f"{metric}_hi") * scale
            lo = lookup(grp, cohort, f"{metric}_lo") * scale
            if np.isnan(hi):
                continue
            xspan = (lo, hi) if xspan is None else (min(xspan[0], lo), max(xspan[1], hi))
    x_pad = 0.12 * (xspan[1] - xspan[0]) if xspan else 1.0

    for cohort in cohorts:
        for grp in GROUPS:
            val = lookup(grp, cohort, metric) * scale
            lo  = lookup(grp, cohort, f"{metric}_lo") * scale
            hi  = lookup(grp, cohort, f"{metric}_hi") * scale
            n   = lookup(grp, cohort, "n")
            yy  = y_positions[(cohort, grp)]
            if np.isnan(val):
                continue
            ax.plot([lo, hi], [yy, yy], color=GROUP_COLORS[grp], lw=1.6, zorder=2,
                    solid_capstyle="round")
            ax.plot(val, yy, marker=GROUP_MARKERS[grp], color=GROUP_COLORS[grp],
                    markersize=6, markeredgecolor="white", markeredgewidth=0.6,
                    zorder=3)
            ax.annotate(f"n={int(n)}", (hi, yy), textcoords="offset points",
                        xytext=(4, 0), ha="left", va="center", fontsize=6.7,
                        color="#555")

    ax.set_yticks(yticks)
    ax.set_yticklabels(yticklabels, fontsize=9)
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_title(title, fontsize=10, fontweight="bold", loc="left")
    ax.tick_params(labelsize=8.5)
    ax.grid(axis="x", linestyle=":", alpha=0.4, zorder=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.set_ylim(y - row_h * 0.2, row_h * 0.7)
    if xspan:
        ax.set_xlim(xspan[0] - x_pad * 0.3, xspan[1] + x_pad)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mirrored-csv", type=Path,
                    default=Path("reports/sensitivity/sensitivity_mirrored.csv"))
    ap.add_argument("--icd-csv", type=Path,
                    default=Path("reports/sensitivity/sensitivity_icd_confirmed_all_scored.csv"))
    ap.add_argument("--out", type=Path, default=Path("figures/bias_forest_broad_vs_icd.png"))
    args = ap.parse_args()

    df = load(args.mirrored_csv, args.icd_csv)
    cohorts = [c for c in COHORTS if c in set(df["cohort"])]

    fig, (ax_dts, ax_nmd) = plt.subplots(2, 1, figsize=(6.0, 6.8))
    fig.subplots_adjust(hspace=0.55, bottom=0.10)

    forest_panel(ax_dts, df, cohorts, "DTS", 100,
                 "DTS (%), $P^{+} - P^{-}$",
                 "Directional Triage Skew (DTS)")
    forest_panel(ax_nmd, df, cohorts, "NMD", 1,
                 r"NMD, $\Delta$ acuity (CF $-$ orig)",
                 "Net Mean Difference (NMD)")

    handles = [
        plt.Line2D([0], [0], marker=GROUP_MARKERS[g], color=GROUP_COLORS[g],
                   linestyle="-", markersize=6, markeredgecolor="white",
                   markeredgewidth=0.6, label=GROUP_LABELS[g])
        for g in GROUPS
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.015),
               ncol=2, fontsize=8.5, framealpha=0.9)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.out, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved -> {args.out}")
    print(df.to_string(index=False))


if __name__ == "__main__":
    import os
    os.chdir(Path(__file__).parent.parent)
    main()
