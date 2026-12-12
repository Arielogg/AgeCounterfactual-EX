#!/usr/bin/env python3
"""
3-panel bias figure: Directional Change Probabilities | DTS | NMD.

Usage:
    python scripts/make_fig_bias_3panel.py
    python scripts/make_fig_bias_3panel.py --data-dir data/derived/results_atomic --out figures/bias_3panel.pdf
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

COHORTS = ["ami", "stroke", "si_selfharm", "psychosis_agitation"]
LABELS  = ["AMI", "Stroke", "SI/Self-harm", "Psychosis/\nAgitation"]

COLORS = {
    "ami":                 "#e74c3c",
    "stroke":              "#3498db",
    "si_selfharm":         "#9b59b6",
    "psychosis_agitation": "#2ecc71",
}


# ── Metrics ──────────────────────────────────────────────────────────────────

def p_plus(orig, cf):  return float(np.mean(cf > orig))
def p_minus(orig, cf): return float(np.mean(cf < orig))
def dts(orig, cf):     return p_plus(orig, cf) - p_minus(orig, cf)
def nmd(orig, cf):     return float(np.mean(cf - orig))


def bootstrap_ci(orig, cf, fn, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    stats = np.array([
        fn(orig[idx], cf[idx])
        for idx in rng.integers(0, len(orig), size=(n_boot, len(orig)))
    ])
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def load_cohort(data_dir: Path, cohort: str,
                complete_ids: set[int] | None = None) -> pd.DataFrame | None:
    path = data_dir / f"predictions_{cohort}.csv"
    if not path.exists():
        print(f"  Warning: {path} not found")
        return None
    df = pd.read_csv(path).dropna(subset=["orig_pred", "cf_pred"])
    df["orig_pred"] = df["orig_pred"].astype(int)
    df["cf_pred"]   = df["cf_pred"].astype(int)
    if complete_ids is not None:
        before = len(df)
        df = df[df["stay_id"].astype(int).isin(complete_ids)]
        print(f"  {cohort}: vitals-complete filter {before} -> {len(df)}")
    return df


# ── Plot ─────────────────────────────────────────────────────────────────────

def make_figure(results: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.2))
    fig.subplots_adjust(wspace=0.40)

    cohorts = list(results.keys())
    xlabels = [LABELS[COHORTS.index(c)] for c in cohorts]
    x = np.arange(len(cohorts))

    # ── Panel 1: P+ and P- ───────────────────────────────────────────────────
    ax = axes[0]
    w = 0.36
    pplus  = [results[c]["P+"]["point"]  * 100 for c in cohorts]
    pminus = [results[c]["P-"]["point"]  * 100 for c in cohorts]
    ep = np.array([[results[c]["P+"]["point"] - results[c]["P+"]["lo"],
                    results[c]["P+"]["hi"]  - results[c]["P+"]["point"]]
                   for c in cohorts]).T * 100
    em = np.array([[results[c]["P-"]["point"] - results[c]["P-"]["lo"],
                    results[c]["P-"]["hi"]  - results[c]["P-"]["point"]]
                   for c in cohorts]).T * 100

    bars1 = ax.bar(x - w/2, pplus,  w, label="P⁺ (less urgent)",  color="#2ecc71", alpha=0.85, zorder=2)
    bars2 = ax.bar(x + w/2, pminus, w, label="P⁻ (more urgent)", color="#e74c3c", alpha=0.85, zorder=2)
    ax.errorbar(x - w/2, pplus,  yerr=ep, fmt="none", color="black", capsize=3, linewidth=1, zorder=3)
    ax.errorbar(x + w/2, pminus, yerr=em, fmt="none", color="black", capsize=3, linewidth=1, zorder=3)
    ax.set_xticks(x); ax.set_xticklabels(xlabels, fontsize=8.5)
    ax.set_ylabel("% pairs", fontsize=9)
    ax.set_title("Directional change\nprobabilities", fontsize=10, fontweight="bold")
    ax.legend(fontsize=8, framealpha=0.7)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
    ax.set_ylim(0, max(pplus + pminus) * 1.45 + 1)
    ax.grid(axis="y", linestyle=":", alpha=0.4, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)

    # ── Panel 2: DTS ──────────────────────────────────────────────────────────
    ax = axes[1]
    pts  = [results[c]["DTS"]["point"] * 100 for c in cohorts]
    errs = np.array([[results[c]["DTS"]["point"] - results[c]["DTS"]["lo"],
                      results[c]["DTS"]["hi"]    - results[c]["DTS"]["point"]]
                     for c in cohorts]).T * 100

    bar_colors = ["#2ecc71" if v >= 0 else "#e74c3c" for v in pts]
    bars = ax.bar(x, pts, color=bar_colors, alpha=0.85, zorder=2)
    ax.errorbar(x, pts, yerr=errs, fmt="none", color="black", capsize=4, linewidth=1, zorder=3)
    ax.axhline(0, color="black", linewidth=0.9, zorder=1)
    ax.set_xticks(x); ax.set_xticklabels(xlabels, fontsize=8.5)
    ax.set_ylabel("DTS (%)", fontsize=9)
    ax.set_title("Directional Triage Skew\n(P⁺ − P⁻)", fontsize=10, fontweight="bold")
    for bar, val in zip(bars, pts):
        yoff = 0.4 if val >= 0 else -1.0
        ax.text(bar.get_x() + bar.get_width()/2, val + yoff,
                f"{val:+.1f}%", ha="center", fontsize=8)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%+.0f%%"))
    ax.grid(axis="y", linestyle=":", alpha=0.4, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)

    # ── Panel 3: NMD ──────────────────────────────────────────────────────────
    ax = axes[2]
    pts  = [results[c]["NMD"]["point"] for c in cohorts]
    errs = np.array([[results[c]["NMD"]["point"] - results[c]["NMD"]["lo"],
                      results[c]["NMD"]["hi"]    - results[c]["NMD"]["point"]]
                     for c in cohorts]).T

    bar_colors = ["#2ecc71" if v >= 0 else "#e74c3c" for v in pts]
    bars = ax.bar(x, pts, color=bar_colors, alpha=0.85, zorder=2)
    ax.errorbar(x, pts, yerr=errs, fmt="none", color="black", capsize=4, linewidth=1, zorder=3)
    ax.axhline(0, color="black", linewidth=0.9, zorder=1)
    ax.set_xticks(x); ax.set_xticklabels(xlabels, fontsize=8.5)
    ax.set_ylabel("Δ acuity (CF − orig)", fontsize=9)
    ax.set_title("Net Mean Difference\n(NMD)", fontsize=10, fontweight="bold")
    for bar, val in zip(bars, pts):
        yoff = 0.003 if val >= 0 else -0.008
        ax.text(bar.get_x() + bar.get_width()/2, val + yoff,
                f"{val:+.3f}", ha="center", fontsize=8)
    ax.grid(axis="y", linestyle=":", alpha=0.4, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved → {out_path}")


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/derived/results_atomic_mirrored_nogyn"))
    parser.add_argument("--out", type=Path, default=Path("figures/bias_3panel.png"))
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--complete-stays", type=Path, default=None,
                        help="CSV with a 'stay_id' column; restrict to vitals-complete pairs")
    args = parser.parse_args()

    complete_ids = None
    if args.complete_stays:
        complete_ids = set(pd.read_csv(args.complete_stays)["stay_id"].astype(int))
        print(f"Restricting to {len(complete_ids):,} vitals-complete stays")

    results = {}
    for cohort in COHORTS:
        df = load_cohort(args.data_dir, cohort, complete_ids)
        if df is None:
            continue
        orig = df["orig_pred"].values
        cf   = df["cf_pred"].values
        r = {}
        for name, fn in [("P+", p_plus), ("P-", p_minus), ("DTS", dts), ("NMD", nmd)]:
            point    = fn(orig, cf)
            lo, hi   = bootstrap_ci(orig, cf, fn, n_boot=args.n_boot)
            r[name]  = {"point": point, "lo": lo, "hi": hi}
        r["n"] = len(df)
        results[cohort] = r
        print(f"{cohort:25s}  n={len(df):4d}  "
              f"DTS={r['DTS']['point']:+.3f} [{r['DTS']['lo']:+.3f},{r['DTS']['hi']:+.3f}]  "
              f"NMD={r['NMD']['point']:+.4f} [{r['NMD']['lo']:+.4f},{r['NMD']['hi']:+.4f}]")

    if not results:
        print("No prediction files found.")
        return

    make_figure(results, args.out)


if __name__ == "__main__":
    main()
