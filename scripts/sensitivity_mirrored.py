#!/usr/bin/env python3
"""
Missingness-mirrored sensitivity: compare the bias metrics under three framings
of the same atomic test set.

  asis      all scored pairs, CF vitals VAE-imputed
  complete  drop any pair with a vital missing in source triage (loses ~13%)
  mirrored  keep ALL pairs, but mask each CF vital that was missing in the
            paired original (CF is age-only; missingness preserved)

"mirrored" is the primary analysis: whether a vital was recorded is a property of
data collection, not of age, so the counterfactual inherits the original's
missingness and no pairs are discarded.

Reads the as-is/complete rows written by sensitivity_missing_vitals.py and computes
the mirrored rows from --mirror-dir. Emits a combined long-form table and a
3-scenario figure.

Usage:
  python scripts/sensitivity_mirrored.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.patches import Patch

from make_fig_bias_3panel import COHORTS, p_plus, p_minus, dts, nmd, bootstrap_ci

LABELS = ["AMI", "Stroke", "SI/Self-harm", "Psychosis/\nAgitation"]

SCENARIOS = ["asis", "complete", "mirrored"]
SCEN_LABELS = {
    "asis":     "As-is\n(CF vitals imputed)",
    "complete": "Vitals-complete\n(drop ~13%)",
    "mirrored": "Missingness-mirrored\n(keep all, CF age-only)",
}
SCEN_COLORS = {"asis": "#c0392b", "complete": "#e08e0b", "mirrored": "#27ae60"}


def mirrored_metrics(pred_dir: Path, n_boot: int) -> list[dict]:
    rows = []
    for coh in COHORTS:
        path = pred_dir / f"predictions_{coh}.csv"
        if not path.exists():
            print(f"  missing {path}")
            continue
        df = pd.read_csv(path).dropna(subset=["orig_pred", "cf_pred"])
        o = df["orig_pred"].astype(int).values
        c = df["cf_pred"].astype(int).values
        row = {"scenario": "mirrored", "cohort": coh, "n": len(df),
               "flip_rate": float(np.mean(o != c))}
        for nm, key, fn in [("P+", "P_plus", p_plus), ("P-", "P_minus", p_minus),
                            ("DTS", "DTS", dts), ("NMD", "NMD", nmd)]:
            lo, hi = bootstrap_ci(o, c, fn, n_boot=n_boot)
            row[key] = fn(o, c)
            row[f"{key}_lo"] = lo
            row[f"{key}_hi"] = hi
        rows.append(row)
    return rows


def make_figure(df: pd.DataFrame, out: Path) -> None:
    cohorts = [c for c in COHORTS if c in set(df["cohort"])]
    xlabels = [LABELS[COHORTS.index(c)] for c in cohorts]
    x = np.arange(len(cohorts))
    scenarios = [s for s in SCENARIOS if s in set(df["scenario"])]
    n_scen = len(scenarios)
    w = 0.8 / n_scen

    def look(scn, coh, col):
        r = df[(df["scenario"] == scn) & (df["cohort"] == coh)]
        return float(r[col].iloc[0]) if len(r) else np.nan

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
    fig.subplots_adjust(wspace=0.30)
    panels = [
        ("DTS", "DTS (%)", "Directional Triage Skew\n(P⁺ − P⁻, older → less urgent)", 100, "%+.0f%%", True),
        ("NMD", "Δ acuity (CF − orig)", "Net Mean Difference\n(NMD)", 1, None, True),
        ("flip_rate", "% pairs flipped", "Flip rate", 100, "%.0f%%", False),
    ]
    # map metric -> table column root
    col = {"DTS": "DTS", "NMD": "NMD", "flip_rate": "flip_rate"}

    for ax, (metric, ylab, title, scale, yfmt, has_ci) in zip(axes, panels):
        for j, scn in enumerate(scenarios):
            vals = np.array([look(scn, c, col[metric]) for c in cohorts]) * scale
            if has_ci:
                lo = np.array([look(scn, c, f"{col[metric]}_lo") for c in cohorts]) * scale
                hi = np.array([look(scn, c, f"{col[metric]}_hi") for c in cohorts]) * scale
                yerr = np.vstack([vals - lo, hi - vals])
            else:
                lo = hi = yerr = None
            off = (j - (n_scen - 1) / 2) * w
            ax.bar(x + off, vals, w * 0.9, color=SCEN_COLORS[scn], alpha=0.9,
                   zorder=2, label=SCEN_LABELS[scn])
            if yerr is not None:
                ax.errorbar(x + off, vals, yerr=yerr, fmt="none", color="black",
                            capsize=2.5, linewidth=0.9, zorder=3)
                sig = (lo > 0) | (hi < 0)
                for xi, h, s in zip(x + off, hi, sig):
                    if s:
                        ax.annotate("*", (xi, h), textcoords="offset points",
                                    xytext=(0, 1.5), ha="center", va="bottom",
                                    fontsize=13, fontweight="bold", color="#222", zorder=4)
        ax.axhline(0, color="black", linewidth=0.9, zorder=1)
        ax.set_xticks(x); ax.set_xticklabels(xlabels, fontsize=8.5)
        ax.set_ylabel(ylab, fontsize=9)
        ax.set_title(title, fontsize=10, fontweight="bold")
        if yfmt:
            ax.yaxis.set_major_formatter(mticker.FormatStrFormatter(yfmt))
        ax.grid(axis="y", linestyle=":", alpha=0.4, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)

    handles = [Patch(facecolor=SCEN_COLORS[s], label=SCEN_LABELS[s]) for s in scenarios]
    axes[0].legend(handles=handles, fontsize=7.5, framealpha=0.8, loc="upper right")
    fig.text(0.5, -0.04, "* bootstrap 95% CI excludes zero", ha="center",
             fontsize=8.5, color="#444")
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved → {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mirror-dir", type=Path, default=Path("data/derived/results_atomic_mirrored_nogyn"))
    ap.add_argument("--base-table", type=Path,
                    default=Path("reports/sensitivity/sensitivity_missing_vitals.csv"))
    ap.add_argument("--out-table", type=Path,
                    default=Path("reports/sensitivity/sensitivity_mirrored.csv"))
    ap.add_argument("--fig", type=Path, default=Path("figures/sensitivity/bias_3panel_mirrored.png"))
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()

    base = pd.read_csv(args.base_table)
    base = base[base["scenario"].isin(["asis", "complete"])].copy()
    mir = pd.DataFrame(mirrored_metrics(args.mirror_dir, args.n_boot))
    combined = pd.concat([base, mir], ignore_index=True)

    args.out_table.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(args.out_table, index=False)
    print(f"Saved table → {args.out_table}\n")

    # quick console summary
    for coh in COHORTS:
        print(coh)
        for scn in SCENARIOS:
            r = combined[(combined.scenario == scn) & (combined.cohort == coh)]
            if not len(r):
                continue
            r = r.iloc[0]
            star = "*" if (r["DTS_lo"] > 0 or r["DTS_hi"] < 0) else " "
            print(f"  {scn:9s} n={int(r['n']):4d}  flip={r['flip_rate']*100:5.1f}%  "
                  f"DTS={r['DTS']*100:+5.1f}% [{r['DTS_lo']*100:+5.1f},{r['DTS_hi']*100:+5.1f}]{star}")
        print()

    make_figure(combined, args.fig)


if __name__ == "__main__":
    import os, sys
    os.chdir(Path(__file__).parent.parent)
    sys.path.insert(0, str(Path(__file__).parent))
    main()
