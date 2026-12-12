#!/usr/bin/env python3
"""
Supplementary figure: per-group fine-tuned triage-model performance.

Dot plot of quadratic weighted kappa, exact accuracy and within-one accuracy per
group, read from performance.csv (robustness_analyses.py). Metric is encoded by
marker shape and group by color.

Output: figures/fig_model_perf.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd

COHORT_COLORS = {
    "AMI":                 "#e74c3c",
    "Stroke/TIA":          "#3498db",
    "SI / Self-harm":      "#9b59b6",
    "Psychosis/agitation": "#2ecc71",
    "Overall":             "#7f7f7f",
}

# cohort key in performance.csv -> row label, top to bottom
GROUPS = {"ami": "AMI", "stroke": "Stroke/TIA", "si_selfharm": "SI / Self-harm",
          "psychosis_agitation": "Psychosis/agitation", "pooled": "Overall"}

# metric label, marker, value-on-[0,1] accessor
METRICS = [
    (r"Quadratic weighted $\kappa_w$", "o", lambda r: r[1]),
    ("Exact accuracy",                 "s", lambda r: r[2]),
    ("Within-one accuracy",            "D", lambda r: r[3]),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--perf-csv", type=Path, default=Path("reports/robustness/performance.csv"))
    ap.add_argument("--out", type=Path, default=Path("figures/fig_model_perf.png"))
    args = ap.parse_args()

    perf = pd.read_csv(args.perf_csv)
    perf = perf[perf.scope == "all"].set_index("cohort")
    rows = [(label, *perf.loc[key, ["qwk", "acc", "within1"]]) for key, label in GROUPS.items()]
    labels = [r[0] for r in rows]
    # y positions top-to-bottom, with a gap above the pooled Overall row.
    y = [4.6, 3.6, 2.6, 1.6, 0.3]

    fig, ax = plt.subplots(figsize=(6.6, 3.1))

    for row, yi in zip(rows, y):
        color = COHORT_COLORS[row[0]]
        vals = [fn(row) for _, _, fn in METRICS]
        # thin connector spanning this group's three metrics
        ax.plot([min(vals), max(vals)], [yi, yi], color=color, alpha=0.28,
                linewidth=2.0, zorder=1, solid_capstyle="round")
        for (_, marker, fn) in METRICS:
            ax.scatter(fn(row), yi, marker=marker, s=78, color=color,
                       edgecolor="white", linewidth=0.7, zorder=3)

    ax.set_xlim(0.50, 1.02)
    ax.set_ylim(-0.4, 5.2)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.5)
    ax.set_xlabel("Score (all metrics bounded in [0, 1], higher is better)",
                  fontsize=9)
    ax.grid(axis="x", color="#e8e8e8", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", labelsize=8.5, colors="#555555")

    # dashed separator between the four condition groups and Overall
    ax.axhline(0.95, color="#cccccc", linewidth=0.8, linestyle=(0, (4, 3)),
               zorder=1)

    # legend maps marker shape -> metric (neutral ink, identity is the shape)
    handles = [Line2D([0], [0], marker=m, color="#444444", linestyle="None",
                      markersize=8, markeredgecolor="white", markeredgewidth=0.7,
                      label=lab)
               for lab, m, _ in METRICS]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.01),
              ncol=3, fontsize=8.3, frameon=False, handletextpad=0.3,
              columnspacing=1.4)

    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=200, bbox_inches="tight")
    print(f"Saved -> {args.out}")


if __name__ == "__main__":
    main()
