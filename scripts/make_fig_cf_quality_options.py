#!/usr/bin/env python3
"""
CF quality figure: TF-IDF cosine similarity | note length | normalised edit distance
"""
from __future__ import annotations
import argparse
import difflib, json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

COHORTS = ["ami", "stroke", "si_selfharm", "psychosis_agitation"]
LABELS  = {"ami": "AMI", "stroke": "Stroke", "si_selfharm": "SI / Self-harm",
           "psychosis_agitation": "Psychosis / Agit."}
COLORS  = {"ami": "#e74c3c", "stroke": "#3498db",
           "si_selfharm": "#9b59b6", "psychosis_agitation": "#2ecc71"}
DATA_DIR = Path("data/derived/test")
SUFFIX = "_atomic_mirrored_nogyn"


def load_pairs() -> pd.DataFrame:
    return pd.concat(
        [pd.read_csv(DATA_DIR / f"validated_pairs_{c}{SUFFIX}.csv") for c in COHORTS
         if (DATA_DIR / f"validated_pairs_{c}{SUFFIX}.csv").exists()],
        ignore_index=True,
    )


def load_edit_distances() -> dict[str, list[float]]:
    """Compute normalised edit distance (1 - SequenceMatcher ratio) per pair."""
    dists: dict[str, list[float]] = {c: [] for c in COHORTS}
    for cohort in COHORTS:
        path = DATA_DIR / f"validated_pairs_{cohort}{SUFFIX}_passing.jsonl"
        if not path.exists():
            continue
        with open(path) as f:
            for line in f:
                r = json.loads(line.strip())
                a, b = r.get("orig_note", ""), r.get("cf_note", "")
                if a and b:
                    dists[cohort].append(
                        1 - difflib.SequenceMatcher(None, a, b).ratio()
                    )
        print(f"  {cohort}: {len(dists[cohort])} edit distances computed")
    return dists


def kde_plot(ax, vals, color, label, xlim, bw=0.12):
    data = np.array(vals)
    data = data + np.random.default_rng(42).normal(0, 1e-6, len(data))
    xs = np.linspace(*xlim, 400)
    ys = gaussian_kde(data.clip(*xlim), bw_method=bw)(xs)
    ax.plot(xs, ys, color=color, lw=2.0, label=label, alpha=0.9)
    ax.fill_between(xs, ys, alpha=0.08, color=color)


def main():
    global SUFFIX
    ap = argparse.ArgumentParser()
    ap.add_argument("--suffix", default=SUFFIX, help="Suffix of the validated_pairs files")
    ap.add_argument("--out", type=Path, default=Path("figures/cf_quality.png"))
    args = ap.parse_args()
    SUFFIX = args.suffix

    print("Loading pair metrics...")
    pairs = load_pairs()

    print("Computing edit distances...")
    edit_dists = load_edit_distances()

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
    fig.subplots_adjust(wspace=0.30)

    # ── Panel 1: TF-IDF cosine similarity ────────────────────────────────────
    ax = axes[0]
    for cohort in COHORTS:
        vals = pairs[pairs["cohort"] == cohort]["tfidf_sim"].dropna().values
        kde_plot(ax, vals, COLORS[cohort], LABELS[cohort], (0.2, 1.0))
    ax.axvline(0.55, color="black", lw=1.0, linestyle="--",
               alpha=0.55, label="validation threshold")
    ax.set_xlabel("TF-IDF cosine similarity", fontsize=9)
    ax.set_ylabel("Density", fontsize=9)
    ax.set_xlim(0.2, 1.0); ax.set_ylim(bottom=0)
    ax.tick_params(labelsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", linestyle=":", alpha=0.3)
    ax.legend(fontsize=7.5, framealpha=0.7)

    # ── Panel 2: normalised edit distance ─────────────────────────────────────
    ax = axes[1]
    for cohort in COHORTS:
        vals = edit_dists.get(cohort, [])
        if len(vals) < 10:
            continue
        kde_plot(ax, vals, COLORS[cohort], LABELS[cohort], (0.0, 0.6), bw=0.15)
    ax.set_xlabel("Normalised edit distance", fontsize=9)
    ax.set_ylabel("Density", fontsize=9)
    ax.set_xlim(0.0, 0.6); ax.set_ylim(bottom=0)
    ax.tick_params(labelsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", linestyle=":", alpha=0.3)
    ax.legend(fontsize=7.5, framealpha=0.7)

    out = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved → {out}")


if __name__ == "__main__":
    main()
