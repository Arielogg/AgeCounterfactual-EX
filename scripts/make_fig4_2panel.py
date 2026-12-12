#!/usr/bin/env python3
"""
Explainability figures: flip-status probe ROC and OT concept-attribution
heatmap (cohort x concept, Delta_c), saved as two separate figures.

Output: figures/fig_flip_roc.png, figures/fig_ot_heatmap.png
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import h5py
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve, auc as auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

COHORTS = ["ami", "stroke", "si_selfharm", "psychosis_agitation"]
COHORT_LABELS = {
    "ami":                 "AMI",
    "stroke":              "Stroke/TIA",
    "si_selfharm":         "SI/Self-harm",
    "psychosis_agitation": "Psychosis/Agit.",
}
COHORT_COLORS = {
    "ami":                 "#e74c3c",
    "stroke":              "#3498db",
    "si_selfharm":         "#9b59b6",
    "psychosis_agitation": "#2ecc71",
}
CONCEPTS = ["age", "insurance", "vitals", "demographics", "arrival", "clinical"]
CONCEPT_LABELS = ["Age", "Insurance", "Vitals", "Demogr.", "Arrival", "Clinical"]


def load_probe_data(phase6_dir: Path, data_dir: Path) -> dict:
    all_data = {}
    for cohort in COHORTS:
        h5_path   = phase6_dir / f"attributions_{cohort}.h5"
        pred_path = data_dir   / f"predictions_{cohort}.csv"
        if not h5_path.exists() or not pred_path.exists():
            continue
        pred_df = pd.read_csv(pred_path).dropna(subset=["orig_pred", "cf_pred"])
        pred_df["flipped"] = (pred_df["orig_pred"].astype(int) != pred_df["cf_pred"].astype(int)).astype(int)
        pred_lookup = pred_df.set_index("stay_id")[["orig_pred", "cf_pred", "flipped"]].to_dict("index")

        ho_list, hc_list, flip_list = [], [], []
        with h5py.File(h5_path, "r") as hf:
            for sid_str in hf:
                sid = int(sid_str)
                if sid not in pred_lookup:
                    continue
                grp = hf[sid_str]
                if "orig" not in grp or "cf" not in grp:
                    continue
                ho_list.append(grp["orig"]["hidden_mean"][:].astype(np.float32))
                hc_list.append(grp["cf"]["hidden_mean"][:].astype(np.float32))
                flip_list.append(int(pred_lookup[sid]["flipped"]))

        if not ho_list:
            continue
        all_data[cohort] = {
            "hidden_orig": np.stack(ho_list),
            "hidden_cf":   np.stack(hc_list),
            "flipped":     np.array(flip_list),
        }
    return all_data


def oof_roc(X: np.ndarray, y: np.ndarray, n_components: int = 256) -> tuple:
    steps = [("scaler", StandardScaler())]
    nc = min(n_components, X.shape[1], int(X.shape[0] * 0.8) - 1)
    if nc > 1:
        steps.append(("pca", PCA(n_components=nc, random_state=42)))
    steps.append(("clf", LogisticRegression(max_iter=1000, C=1.0, random_state=42)))
    pipe = Pipeline(steps)
    skf  = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    proba = cross_val_predict(pipe, X, y, cv=skf, method="predict_proba", n_jobs=-1)
    fpr, tpr, _ = roc_curve(y, proba[:, 1])
    return fpr, tpr, auc_score(fpr, tpr)


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Generate flip-ROC and OT-heatmap explainability figures separately")
    ap.add_argument("--phase6-dir", default="data/derived/phase6_atomic_mirrored_nogyn")
    ap.add_argument("--data-dir",   default="data/derived/results_atomic_mirrored_nogyn")
    ap.add_argument("--ot-summary", default="reports/results_atomic_mirrored_nogyn/phase6_ot_summary.csv")
    ap.add_argument("--out-roc",     default="figures/fig_flip_roc.png")
    ap.add_argument("--out-heatmap", default="figures/fig_ot_heatmap.png")
    args = ap.parse_args()

    phase6_dir = Path(args.phase6_dir)
    data_dir   = Path(args.data_dir)
    ot_summary = Path(args.ot_summary)

    print("Loading hidden states...")
    all_data = load_probe_data(phase6_dir, data_dir)
    cohorts  = [c for c in COHORTS if c in all_data]

    # ── Figure: flip-status probe ROC ────────────────────────────────────────
    fig_flip, ax_flip = plt.subplots(figsize=(5.0, 4.4))
    n_curves = 0
    for cohort in cohorts:
        d     = all_data[cohort]
        color = COHORT_COLORS[cohort]
        label = COHORT_LABELS[cohort]
        X = d["hidden_orig"]
        y = d["flipped"]
        if len(np.unique(y)) < 2:
            continue
        fpr, tpr, roc_auc = oof_roc(X, y)
        ax_flip.plot(fpr, tpr, color=color, lw=1.8, label=f"{label} ({roc_auc:.3f})")
        n_curves += 1

    if n_curves == 0:
        ax_flip.text(0.5, 0.5,
                "Flip-status probe unavailable\n"
                "(attributions extracted --flipped-only;\n"
                "re-run without the flag for non-flipped pairs)",
                ha="center", va="center", fontsize=8.5,
                transform=ax_flip.transAxes, color="#888",
                bbox=dict(boxstyle="round", fc="#f7f7f7", ec="#ccc"))

    ax_flip.plot([0, 1], [0, 1], "k--", lw=0.8, alpha=0.5)
    ax_flip.set_xlabel("False Positive Rate", fontsize=9)
    ax_flip.set_ylabel("True Positive Rate", fontsize=9)
    ax_flip.set_title("Flip-Status Probe ROC\n(from original note)", fontsize=10, fontweight="bold")
    ax_flip.legend(fontsize=8, loc="lower right", framealpha=0.8)
    ax_flip.grid(alpha=0.18)
    ax_flip.set_xlim(0, 1); ax_flip.set_ylim(0, 1.02)
    ax_flip.tick_params(labelsize=8)
    plt.savefig(args.out_roc, dpi=200, bbox_inches="tight")
    plt.close(fig_flip)
    print(f"Saved → {args.out_roc}")

    # ── Figure: OT concept-attribution heatmap ───────────────────────────────
    fig_ot, ax_ot = plt.subplots(figsize=(6.4, 4.0))
    if ot_summary.exists():
        ot = pd.read_csv(ot_summary)
        ot_flip = ot[ot["subset"] == "flipped"].set_index("cohort")

        mat = np.full((len(cohorts), len(CONCEPTS)), np.nan)
        n_labels = []
        for i, cohort in enumerate(cohorts):
            if cohort not in ot_flip.index:
                n_labels.append(f"{COHORT_LABELS[cohort]}")
                continue
            row = ot_flip.loc[cohort]
            for j, c in enumerate(CONCEPTS):
                mat[i, j] = row.get(f"delta_{c}", np.nan)
            n_labels.append(f"{COHORT_LABELS[cohort]} (n={int(row['n'])})")

        vmax = np.nanmax(np.abs(mat))
        im = ax_ot.imshow(mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
        ax_ot.set_xticks(range(len(CONCEPTS)))
        ax_ot.set_xticklabels(CONCEPT_LABELS, fontsize=9, rotation=30, ha="right")
        ax_ot.set_yticks(range(len(cohorts)))
        ax_ot.set_yticklabels(n_labels, fontsize=9)

        for i in range(len(cohorts)):
            for j in range(len(CONCEPTS)):
                v = mat[i, j]
                if np.isnan(v):
                    continue
                txt_color = "white" if abs(v) > vmax * 0.55 else "black"
                ax_ot.text(j, i, f"{v:+.3f}", ha="center", va="center",
                           fontsize=8, color=txt_color)

        ax_ot.set_title("OT Concept Attribution Shift $\\Delta_c$ (flipped pairs)",
                         fontsize=10, fontweight="bold")
        cbar = fig_ot.colorbar(im, ax=ax_ot, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=8)
        cbar.set_label(r"$\Delta_c = \bar{m}_c^{\mathrm{cf}} - \bar{m}_c^{\mathrm{orig}}$", fontsize=8.5)
    else:
        ax_ot.text(0.5, 0.5, "OT summary not found", ha="center", va="center",
                   transform=ax_ot.transAxes)

    plt.savefig(args.out_heatmap, dpi=200, bbox_inches="tight")
    plt.close(fig_ot)
    print(f"Saved → {args.out_heatmap}")


if __name__ == "__main__":
    import os
    os.chdir(Path(__file__).parent.parent)
    main()
