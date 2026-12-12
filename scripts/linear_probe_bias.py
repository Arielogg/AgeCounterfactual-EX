#!/usr/bin/env python3
"""
Phase 6b: Linear probe analysis on model hidden states.

Trains logistic regression probes on mean-pooled final-layer hidden states
to quantify what information the fine-tuned triage model encodes:

  Probe 1 — Age group:    young (orig notes, age 18-40) vs old (CF notes, age 58-80)
  Probe 2 — Flip status:  paired notes where prediction flipped vs stayed the same
  Probe 3 — Acuity level: predicted acuity 1 vs 2 vs 3 vs 4

For each probe:
  - 5-fold stratified cross-validation
  - Mean AUC (for binary) / macro-AUC (for multiclass)
  - Top informative dimensions by linear weight L1 norm

Outputs a 3-panel figure + CSV summary.

Input:
    {phase6-dir}/attributions_{cohort}.h5  (from extract_token_attributions.py)
    {data-dir}/predictions_{cohort}.csv    (from predict_triage.py)

Output:
    {report-dir}/phase6_linear_probe.png
    {report-dir}/phase6_linear_probe.csv

Usage:
    python scripts/linear_probe_bias.py
    python scripts/linear_probe_bias.py --cohorts ami stroke
    python scripts/linear_probe_bias.py --n-components 128  # PCA before probe
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve, auc as auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, cross_val_predict
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline

logger = logging.getLogger(__name__)

COHORTS = ["ami", "stroke", "si_selfharm", "psychosis_agitation"]
COHORT_COLORS = {
    "ami":                  "#e74c3c",
    "stroke":               "#3498db",
    "si_selfharm":          "#9b59b6",
    "psychosis_agitation":  "#2ecc71",
}


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_hidden_states(h5_path: Path, pred_df: pd.DataFrame) -> dict:
    """
    Load mean-pooled hidden states from HDF5 file.

    Returns a dict with keys: stay_ids, hidden_orig, hidden_cf,
    flipped, orig_pred, cf_pred
    """
    stay_ids, hidden_orig, hidden_cf = [], [], []
    flipped_flags, orig_preds, cf_preds = [], [], []

    # Build lookup from predictions
    pred_lookup = pred_df.set_index("stay_id")[["orig_pred", "cf_pred", "flipped"]].to_dict("index")

    with h5py.File(h5_path, "r") as hf:
        for sid_str in hf:
            stay_id = int(sid_str)
            if stay_id not in pred_lookup:
                continue
            grp = hf[sid_str]
            if "orig" not in grp or "cf" not in grp:
                continue

            ho = grp["orig"]["hidden_mean"][:].astype(np.float32)
            hc = grp["cf"]["hidden_mean"][:].astype(np.float32)

            row = pred_lookup[stay_id]
            stay_ids.append(stay_id)
            hidden_orig.append(ho)
            hidden_cf.append(hc)
            flipped_flags.append(int(row["flipped"]))
            orig_preds.append(int(row["orig_pred"]))
            cf_preds.append(int(row["cf_pred"]))

    return {
        "stay_ids":   np.array(stay_ids),
        "hidden_orig": np.stack(hidden_orig),   # (N, hidden_dim)
        "hidden_cf":   np.stack(hidden_cf),
        "flipped":     np.array(flipped_flags),
        "orig_pred":   np.array(orig_preds),
        "cf_pred":     np.array(cf_preds),
    }


# ---------------------------------------------------------------------------
# Probe training
# ---------------------------------------------------------------------------

def train_probe(
    X: np.ndarray,
    y: np.ndarray,
    n_components: int | None,
    cv: int = 5,
    multiclass: bool = False,
) -> dict:
    """
    Train a logistic regression probe with optional PCA preprocessing.
    Returns AUC scores (cross-validated) + fitted pipeline.
    """
    if len(np.unique(y)) < 2:
        return {"mean_auc": np.nan, "std_auc": np.nan, "pipeline": None}

    steps = [("scaler", StandardScaler())]
    if n_components:
        # Cap to min(n_components, features, train_fold_size) to avoid PCA errors on small cohorts
        train_fold_size = int(X.shape[0] * (cv - 1) / cv)
        nc = min(n_components, X.shape[1], train_fold_size)
        if nc > 0 and nc < X.shape[1]:
            steps.append(("pca", PCA(n_components=nc, random_state=42)))

    if multiclass:
        clf = OneVsRestClassifier(LogisticRegression(max_iter=1000, C=1.0, random_state=42))
        scoring = "roc_auc_ovr_weighted"
    else:
        clf = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
        scoring = "roc_auc"

    steps.append(("clf", clf))
    pipe = Pipeline(steps)

    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
    scores = cross_val_score(pipe, X, y, cv=skf, scoring=scoring, n_jobs=-1)
    oof_proba = cross_val_predict(pipe, X, y, cv=skf, method="predict_proba", n_jobs=-1)
    pipe.fit(X, y)

    return {
        "mean_auc": scores.mean(),
        "std_auc":  scores.std(),
        "pipeline": pipe,
        "scores":   scores,
        "oof_proba": oof_proba,
        "y":         y,
    }


def probe_age_group(data: dict, n_components: int | None) -> dict:
    """
    Probe 1: Can hidden states distinguish young (orig) vs old (CF)?
    Stack orig and CF notes as separate observations.
    """
    N = len(data["hidden_orig"])
    X = np.vstack([data["hidden_orig"], data["hidden_cf"]])  # (2N, dim)
    y = np.array([0] * N + [1] * N)  # 0=young, 1=old
    result = train_probe(X, y, n_components)
    result["label"] = "Age group (young=0 / old=1)"
    result["n"] = len(y)
    # Split OOF probabilities back into per-note P(old) for orig and CF
    if result.get("oof_proba") is not None:
        result["proba_orig"] = result["oof_proba"][:N, 1]
        result["proba_cf"]   = result["oof_proba"][N:, 1]
    return result


def probe_flip_status(data: dict, n_components: int | None) -> dict:
    """
    Probe 2: Can orig note hidden states predict whether the pair will flip?
    """
    X = data["hidden_orig"]
    y = data["flipped"]
    result = train_probe(X, y, n_components)
    result["label"] = "Prediction flip (from orig note)"
    result["n"] = len(y)
    return result


def probe_acuity(data: dict, n_components: int | None) -> dict:
    """
    Probe 3: Can hidden states predict the model's acuity output?
    Use orig notes and their predicted acuity.
    """
    X = data["hidden_orig"]
    y = data["orig_pred"]
    result = train_probe(X, y, n_components, multiclass=True)
    result["label"] = "Predicted acuity (1-4)"
    result["n"] = len(y)
    return result


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------

def plot_results(all_results: dict, out_path: Path):
    """
    Point-spread plot: per-fold AUC as jittered dots, mean as horizontal bar,
    chance line at 0.5.
    all_results: {cohort: {"age": ..., "flip": ..., "acuity": ...}}
    """
    cohorts = [c for c in COHORTS if c in all_results]
    probe_keys = ["age", "flip", "acuity"]
    probe_labels = [
        "Age group\n(orig vs CF notes)",
        "Flip prediction\n(from orig note)",
        "Acuity decoding\n(orig note → pred)",
    ]

    rng = np.random.default_rng(0)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Phase 6: Linear Probe Analysis — Hidden State Informativeness", fontsize=13, y=1.01)

    for ax, pkey, plabel in zip(axes, probe_keys, probe_labels):
        for ci, cohort in enumerate(cohorts):
            res = all_results[cohort][pkey]
            color = COHORT_COLORS[cohort]
            mean_auc = res["mean_auc"]
            fold_scores = res.get("scores", np.array([]))

            if np.isnan(mean_auc):
                continue

            # Jitter dots for each fold
            if len(fold_scores):
                jitter = rng.uniform(-0.15, 0.15, size=len(fold_scores))
                ax.scatter(
                    ci + jitter, fold_scores,
                    color=color, alpha=0.6, s=40, zorder=4, linewidths=0,
                )

            # Mean bar (thick horizontal line)
            ax.plot([ci - 0.3, ci + 0.3], [mean_auc, mean_auc],
                    color=color, linewidth=3, zorder=5, solid_capstyle="round")

            # Annotate mean
            ax.text(ci, mean_auc + 0.025, f"{mean_auc:.2f}",
                    ha="center", va="bottom", fontsize=9, fontweight="bold", color=color)

        ax.axhline(0.5, color="black", linestyle="--", linewidth=1, label="Chance (0.5)", zorder=2)
        ax.set_ylim(0.35, 1.08)
        ax.set_ylabel("AUC (5-fold CV)")
        ax.set_title(plabel)
        ax.set_xticks(range(len(cohorts)))
        ax.set_xticklabels([c.capitalize() for c in cohorts], rotation=15)
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Saved probe plot → %s", out_path)


# ---------------------------------------------------------------------------
# Plot 1: ROC curves — one panel per probe type, cohorts as lines
# ---------------------------------------------------------------------------

def plot_roc_curves(all_results: dict, out_path: Path):
    cohorts = [c for c in COHORTS if c in all_results]
    probe_keys   = ["age",                          "flip",                         "acuity"]
    probe_labels = ["Age Group\n(orig vs CF notes)", "Flip Status\n(from orig note)", "Acuity Decoding\n(orig note → pred)"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Linear Probe ROC Curves", fontsize=13, y=1.01)

    for ax, pkey, plabel in zip(axes, probe_keys, probe_labels):
        for cohort in cohorts:
            res = all_results[cohort][pkey]
            oof_proba = res.get("oof_proba")
            y         = res.get("y")
            color     = COHORT_COLORS[cohort]
            if oof_proba is None or y is None:
                continue

            if pkey == "acuity":
                classes = sorted(np.unique(y))
                y_bin = label_binarize(y, classes=classes)
                all_fpr = np.unique(np.concatenate(
                    [roc_curve(y_bin[:, i], oof_proba[:, i])[0] for i in range(len(classes))]
                ))
                mean_tpr = np.zeros_like(all_fpr)
                for i in range(len(classes)):
                    fpr_i, tpr_i, _ = roc_curve(y_bin[:, i], oof_proba[:, i])
                    mean_tpr += np.interp(all_fpr, fpr_i, tpr_i)
                mean_tpr /= len(classes)
                roc_auc = auc_score(all_fpr, mean_tpr)
                ax.plot(all_fpr, mean_tpr, color=color, lw=2,
                        label=f"{cohort} (AUC={roc_auc:.3f})")
            else:
                fpr, tpr, _ = roc_curve(y, oof_proba[:, 1])
                roc_auc = auc_score(fpr, tpr)
                ax.plot(fpr, tpr, color=color, lw=2,
                        label=f"{cohort} (AUC={roc_auc:.3f})")

        ax.plot([0, 1], [0, 1], "k--", lw=1, label="Chance")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title(plabel)
        ax.legend(fontsize=8, loc="lower right")
        ax.grid(alpha=0.2)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Saved ROC curves → %s", out_path)


# ---------------------------------------------------------------------------
# Plot 2: Age-probe confidence shift — P(old|orig) vs P(old|CF)
# ---------------------------------------------------------------------------

def plot_age_confidence_shift(all_results: dict, out_path: Path):
    cohorts = [c for c in COHORTS if c in all_results]
    fig, axes = plt.subplots(1, len(cohorts), figsize=(4.5 * len(cohorts), 4.5))
    if len(cohorts) == 1:
        axes = [axes]

    fig.suptitle(
        "Age Probe: Confidence Shift from Original to Counterfactual Note\n"
        "Points above diagonal = model believes CF note is older",
        fontsize=12, y=1.02,
    )

    for ax, cohort in zip(axes, cohorts):
        res     = all_results[cohort]["age"]
        flipped = all_results[cohort]["_data"]["flipped"]
        p_orig  = res.get("proba_orig")
        p_cf    = res.get("proba_cf")
        if p_orig is None or p_cf is None:
            ax.set_title(cohort)
            ax.axis("off")
            continue

        for flip_val, color, label, alpha, size in [
            (0, "steelblue", "Not flipped", 0.25, 8),
            (1, "#e74c3c",   "Flipped",     0.55, 12),
        ]:
            m = flipped == flip_val
            ax.scatter(p_orig[m], p_cf[m], c=color, alpha=alpha, s=size,
                       linewidths=0, label=f"{label} (n={m.sum()})")

        ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6)
        ax.axhline(0.5, color="gray", lw=0.5, ls=":")
        ax.axvline(0.5, color="gray", lw=0.5, ls=":")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("P(old | original note)", fontsize=9)
        ax.set_ylabel("P(old | CF note)" if cohort == cohorts[0] else "", fontsize=9)
        ax.set_title(cohort.replace("_", "\n"), fontsize=10)
        ax.legend(fontsize=7, loc="upper left", framealpha=0.7)
        ax.set_aspect("equal")
        ax.grid(alpha=0.15)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Saved age confidence shift → %s", out_path)


# ---------------------------------------------------------------------------
# Plot 3: Cosine distance between hidden states, split by flip status
# ---------------------------------------------------------------------------

def plot_cosine_distance(all_data: dict, out_path: Path):
    cohorts = [c for c in COHORTS if c in all_data]
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    axes = axes.flatten()
    fig.suptitle(
        "Representation Distance: Original vs Counterfactual Hidden States\n"
        "Flipped pairs should be farther apart in the model's representation space",
        fontsize=12, y=1.02,
    )

    xs = np.linspace(0, 1, 300)

    for ax, cohort in zip(axes, cohorts):
        d = all_data[cohort]
        h_orig  = d["hidden_orig"].astype(np.float64)
        h_cf    = d["hidden_cf"].astype(np.float64)
        flipped = d["flipped"]

        norms_o = np.linalg.norm(h_orig, axis=1, keepdims=True)
        norms_c = np.linalg.norm(h_cf,   axis=1, keepdims=True)
        cos_sim  = (h_orig / norms_o * h_cf / norms_c).sum(axis=1)
        cos_dist = np.clip(1.0 - cos_sim, 0, 2)

        for flip_val, color, label in [
            (0, "steelblue", "Not flipped"),
            (1, "#e74c3c",   "Flipped"),
        ]:
            vals = cos_dist[flipped == flip_val]
            if len(vals) < 5:
                continue
            kde = gaussian_kde(vals, bw_method="scott")
            ys  = kde(xs)
            ax.fill_between(xs, ys, alpha=0.25, color=color)
            ax.plot(xs, ys, color=color, lw=2,
                    label=f"{label} (n={len(vals)}, μ={vals.mean():.3f})")

        ax.set_xlabel("Cosine distance (1 − cos sim)", fontsize=9)
        ax.set_ylabel("Density", fontsize=9)
        ax.set_title(cohort.replace("_", "\n"), fontsize=10)
        ax.legend(fontsize=8, framealpha=0.7)
        ax.grid(alpha=0.2)
        ax.set_xlim(0, min(cos_dist.max() * 1.1, 1.5))

    # Hide any unused panels
    for ax in axes[len(cohorts):]:
        ax.set_visible(False)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Saved cosine distance plot → %s", out_path)


# ---------------------------------------------------------------------------
# 2D embedding plot (UMAP / PCA) with logistic probe boundary
# ---------------------------------------------------------------------------

def plot_embedding(all_data: dict[str, dict], out_path: Path, use_umap: bool = True):
    """
    Fit one shared UMAP(3D) on all cohorts, then save three separate figures —
    one per ESI acuity level (1, 2, 3).  Each figure is a 1×4 grid of 3D scatter
    plots (one panel per cohort), coloured by flip status.

    Saves: phase6_embedding_esi{1,2,3}.png  (out_path stem is used as prefix)
    """
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 — registers 3d projection

    try:
        import umap as umap_lib
        _umap_ok = True
    except ImportError:
        _umap_ok = False
        logger.warning("umap-learn not available, falling back to PCA for 3D embedding")

    cohorts = [c for c in COHORTS if c in all_data]
    ACUITY_LEVELS = [1, 2, 3]

    # --- Pool all cohorts ---
    X_list, y_flip_list, y_acuity_list, cohort_list = [], [], [], []
    for cohort in cohorts:
        d = all_data[cohort]
        X_list.append(d["hidden_orig"].astype(np.float32))
        y_flip_list.append(d["flipped"])
        y_acuity_list.append(d["orig_pred"])
        cohort_list.append(np.full(len(d["flipped"]), cohort))

    X_all      = np.vstack(X_list)
    y_flip     = np.concatenate(y_flip_list)
    y_acuity   = np.concatenate(y_acuity_list)
    cohort_arr = np.concatenate(cohort_list)

    # --- Shared PCA(50) → UMAP(3) ---
    logger.info("Fitting PCA(50) on %d samples...", len(X_all))
    X_scaled = StandardScaler().fit_transform(X_all)
    n_pca = min(50, X_all.shape[0] - 1, X_all.shape[1])
    X_pca = PCA(n_components=n_pca, random_state=42).fit_transform(X_scaled)

    if use_umap and _umap_ok:
        logger.info("Fitting UMAP(3)...")
        reducer = umap_lib.UMAP(n_components=3, random_state=42,
                                n_neighbors=20, min_dist=0.1, metric="cosine")
        X_3d = reducer.fit_transform(X_pca)
        method_label = "UMAP"
    else:
        X_3d = PCA(n_components=3, random_state=42).fit_transform(X_pca)
        method_label = "PCA"

    out_stem = out_path.parent / out_path.stem  # e.g. {report-dir}/phase6_embedding

    # --- One figure per acuity level ---
    for level in ACUITY_LEVELS:
        mask_level = y_acuity == level
        X_lev    = X_3d[mask_level]
        flip_lev = y_flip[mask_level]
        coh_lev  = cohort_arr[mask_level]

        fig = plt.figure(figsize=(5 * len(cohorts), 5))
        fig.suptitle(
            f"Phase 6: {method_label} Hidden States — ESI {level} "
            f"(n={mask_level.sum()})  ·  colour = flip status",
            fontsize=12,
        )

        for ci, cohort in enumerate(cohorts):
            ax = fig.add_subplot(1, len(cohorts), ci + 1, projection="3d")
            m_cohort = coh_lev == cohort

            X_c    = X_lev[m_cohort]
            flip_c = flip_lev[m_cohort]

            if len(X_c) < 10 or len(np.unique(flip_c)) < 2:
                ax.set_title(f"{cohort.capitalize()}\n(insufficient data)")
                continue

            # --- Scatter ---
            for flip_val, color, alpha, size, label in [
                (0, "steelblue", 0.25, 8,  "Not flipped"),
                (1, "#e74c3c",   0.85, 14, "Flipped"),
            ]:
                m = flip_c == flip_val
                if m.sum() == 0:
                    continue
                ax.scatter(X_c[m, 0], X_c[m, 1], X_c[m, 2],
                           c=color, s=size, alpha=alpha,
                           linewidths=0, label=f"{label} (n={m.sum()})",
                           depthshade=True)

            # --- Decision plane ---
            # Fit logistic probe in 3D UMAP space for this cohort/level
            probe_3d = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
            probe_3d.fit(X_c, flip_c)
            w = probe_3d.coef_[0]       # (3,)
            b = probe_3d.intercept_[0]  # scalar

            # Plane: w[0]*x + w[1]*y + w[2]*z + b = 0
            # Solve for z (or whichever axis has largest |w| component, for stability)
            dominant = int(np.argmax(np.abs(w)))
            others   = [i for i in range(3) if i != dominant]

            pad = 0.5
            rng0 = np.linspace(X_c[:, others[0]].min() - pad,
                                X_c[:, others[0]].max() + pad, 40)
            rng1 = np.linspace(X_c[:, others[1]].min() - pad,
                                X_c[:, others[1]].max() + pad, 40)
            g0, g1 = np.meshgrid(rng0, rng1)
            # dominant-axis coordinate from plane equation
            g_dom = (-w[others[0]] * g0 - w[others[1]] * g1 - b) / w[dominant]

            # Clip plane to data range
            dom_min = X_c[:, dominant].min() - pad
            dom_max = X_c[:, dominant].max() + pad
            g_dom = np.clip(g_dom, dom_min, dom_max)

            # Assemble (x, y, z) in the correct axis order
            coords = [None, None, None]
            coords[others[0]]  = g0
            coords[others[1]]  = g1
            coords[dominant]   = g_dom

            ax.plot_surface(
                coords[0], coords[1], coords[2],
                alpha=0.25, color=COHORT_COLORS[cohort],
                linewidth=0, antialiased=True, zorder=2,
            )
            # Wireframe outline so the plane is clearly visible
            ax.plot_wireframe(
                coords[0], coords[1], coords[2],
                color=COHORT_COLORS[cohort], alpha=0.5,
                linewidth=0.3, rstride=4, cstride=4, zorder=3,
            )

            ax.set_title(cohort.capitalize(), fontsize=11)
            ax.set_xlabel(f"{method_label}-1", fontsize=7, labelpad=1)
            ax.set_ylabel(f"{method_label}-2", fontsize=7, labelpad=1)
            ax.set_zlabel(f"{method_label}-3", fontsize=7, labelpad=1)
            ax.tick_params(labelsize=6)
            ax.legend(fontsize=7, loc="upper left", framealpha=0.6)

        plt.tight_layout()
        fig_path = Path(f"{out_stem}_esi{level}.png")
        plt.savefig(fig_path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info("Saved ESI-%d embedding → %s", level, fig_path)


# ---------------------------------------------------------------------------
# Embedding shift plot: orig → CF displacement in shared UMAP space
# ---------------------------------------------------------------------------

def plot_embedding_shift(all_data: dict[str, dict], out_path: Path, use_umap: bool = True):
    """
    Embed ALL notes (orig + CF) in a single shared UMAP(2) space.
    For each pair draw a line from the orig point to the CF point.
    Stratified into 3 figures (one per ESI level), each a 1×4 grid (one per cohort).

    Colour:
      Flipped pairs    → red line + red dot at orig
      Not-flipped      → lightgray line + gray dot at orig
    CF endpoint always drawn as a small open circle so direction is clear.

    Saves: {out_path.stem}_shift_esi{1,2,3}.png
    """
    try:
        import umap as umap_lib
        _umap_ok = True
    except ImportError:
        _umap_ok = False
        logger.warning("umap-learn not available — falling back to PCA")

    cohorts = [c for c in COHORTS if c in all_data]
    ACUITY_LEVELS = [1, 2, 3]

    # --- Pool orig AND CF hidden states together ---
    X_orig_list, X_cf_list = [], []
    y_flip_list, y_acuity_list, cohort_list = [], [], []

    for cohort in cohorts:
        d = all_data[cohort]
        n = len(d["flipped"])
        X_orig_list.append(d["hidden_orig"].astype(np.float32))
        X_cf_list.append(d["hidden_cf"].astype(np.float32))
        y_flip_list.append(d["flipped"])
        y_acuity_list.append(d["orig_pred"])
        cohort_list.append(np.full(n, cohort))

    X_orig  = np.vstack(X_orig_list)
    X_cf    = np.vstack(X_cf_list)
    y_flip  = np.concatenate(y_flip_list)
    y_acuity = np.concatenate(y_acuity_list)
    cohort_arr = np.concatenate(cohort_list)

    # Fit on orig + CF stacked so both live in the same manifold
    X_all = np.vstack([X_orig, X_cf])
    n_orig = len(X_orig)

    logger.info("Fitting PCA(50) on %d points (orig + CF)...", len(X_all))
    X_scaled = StandardScaler().fit_transform(X_all)
    n_pca = min(50, X_all.shape[0] - 1, X_all.shape[1])
    X_pca = PCA(n_components=n_pca, random_state=42).fit_transform(X_scaled)

    if use_umap and _umap_ok:
        logger.info("Fitting UMAP(2) on %d points...", len(X_all))
        reducer = umap_lib.UMAP(n_components=2, random_state=42,
                                n_neighbors=20, min_dist=0.1, metric="cosine")
        X_2d = reducer.fit_transform(X_pca)
        method_label = "UMAP"
    else:
        X_2d = PCA(n_components=2, random_state=42).fit_transform(X_pca)
        method_label = "PCA"

    emb_orig = X_2d[:n_orig]   # (N, 2)  — orig positions
    emb_cf   = X_2d[n_orig:]   # (N, 2)  — CF  positions

    out_stem = out_path.parent / out_path.stem

    for level in ACUITY_LEVELS:
        mask_level = y_acuity == level
        fig, axes = plt.subplots(1, len(cohorts), figsize=(5 * len(cohorts), 5),
                                 sharex=False, sharey=False)
        if len(cohorts) == 1:
            axes = [axes]

        fig.suptitle(
            f"Phase 6: Orig → CF displacement in {method_label} space — ESI {level}\n"
            "Red = flipped prediction · Gray = unchanged",
            fontsize=12,
        )

        for ax, cohort in zip(axes, cohorts):
            mask = mask_level & (cohort_arr == cohort)
            if mask.sum() == 0:
                ax.set_title(f"{cohort.capitalize()}\n(no data)")
                ax.axis("off")
                continue

            o = emb_orig[mask]   # orig positions  (M, 2)
            c = emb_cf[mask]     # CF   positions  (M, 2)
            f = y_flip[mask]     # flip label      (M,)

            # Draw lines first (behind points)
            for i in range(len(o)):
                color = "#e74c3c" if f[i] else "#cccccc"
                lw    = 0.8      if f[i] else 0.4
                alpha = 0.6      if f[i] else 0.3
                ax.plot([o[i, 0], c[i, 0]], [o[i, 1], c[i, 1]],
                        color=color, lw=lw, alpha=alpha, zorder=1)

            # Orig points
            for flip_val, color, size, alpha, zorder in [
                (0, "#888888", 12, 0.45, 2),
                (1, "#e74c3c", 18, 0.85, 3),
            ]:
                m = f == flip_val
                ax.scatter(o[m, 0], o[m, 1], c=color, s=size, alpha=alpha,
                           linewidths=0, zorder=zorder,
                           label=f"{'Flipped' if flip_val else 'Not flipped'} (n={m.sum()})")

            # CF endpoints — small open circles so you see where they land
            for flip_val, color in [(0, "#aaaaaa"), (1, "#c0392b")]:
                m = f == flip_val
                ax.scatter(c[m, 0], c[m, 1], s=10, facecolors="none",
                           edgecolors=color, linewidths=0.6, alpha=0.6, zorder=4)

            ax.set_title(cohort.capitalize(), fontsize=11)
            ax.set_xlabel(f"{method_label}-1", fontsize=8)
            ax.set_ylabel(f"{method_label}-2" if cohort == cohorts[0] else "", fontsize=8)
            ax.tick_params(labelsize=7)
            ax.legend(fontsize=7, loc="upper left", framealpha=0.7)
            ax.grid(alpha=0.15)

        plt.tight_layout()
        fig_path = Path(f"{out_stem}_shift_esi{level}.png")
        plt.savefig(fig_path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info("Saved ESI-%d shift plot → %s", level, fig_path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Phase 6b: Linear probe analysis")
    ap.add_argument("--cohorts",      nargs="+", default=["all"])
    ap.add_argument("--phase6-dir",   default="data/derived/phase6_atomic_mirrored_nogyn")
    ap.add_argument("--data-dir",     default="data/derived/results_atomic_mirrored_nogyn")
    ap.add_argument("--report-dir",   default="reports/results_atomic_mirrored_nogyn")
    ap.add_argument("--n-components", type=int, default=256,
                    help="PCA components before probe (None to skip PCA)")
    ap.add_argument("--cv",           type=int, default=5)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    Path(args.report_dir).mkdir(parents=True, exist_ok=True)

    cohorts = COHORTS if "all" in args.cohorts else args.cohorts

    all_results = {}
    rows = []

    for cohort in cohorts:
        h5_path   = Path(args.phase6_dir) / f"attributions_{cohort}.h5"
        pred_path = Path(args.data_dir)   / f"predictions_{cohort}.csv"

        if not h5_path.exists():
            logger.warning("HDF5 not found for %s: %s — skipping", cohort, h5_path)
            continue
        if not pred_path.exists():
            logger.warning("Predictions not found for %s — skipping", cohort)
            continue

        logger.info("=== %s ===", cohort)
        pred_df = pd.read_csv(pred_path).dropna(subset=["orig_pred", "cf_pred"])
        pred_df["orig_pred"] = pred_df["orig_pred"].astype(int)
        pred_df["cf_pred"]   = pred_df["cf_pred"].astype(int)
        pred_df["flipped"]   = (pred_df["orig_pred"] != pred_df["cf_pred"]).astype(int)

        data = load_hidden_states(h5_path, pred_df)
        if len(data["stay_ids"]) < 20:
            logger.warning("Too few samples (%d) for %s — skipping", len(data["stay_ids"]), cohort)
            continue

        logger.info("  Loaded %d pairs (%.1f%% flipped)", len(data["stay_ids"]), data["flipped"].mean() * 100)

        nc = args.n_components if args.n_components < data["hidden_orig"].shape[1] else None

        res_age    = probe_age_group(data, nc)
        res_flip   = probe_flip_status(data, nc)
        res_acuity = probe_acuity(data, nc)

        for pname, r in [("age", res_age), ("flip", res_flip), ("acuity", res_acuity)]:
            logger.info("  Probe %-10s → AUC %.3f ± %.3f  (n=%d)", pname, r["mean_auc"], r["std_auc"], r["n"])
            rows.append({
                "cohort":   cohort,
                "probe":    pname,
                "label":    r["label"],
                "n":        r["n"],
                "mean_auc": r["mean_auc"],
                "std_auc":  r["std_auc"],
            })

        all_results[cohort] = {"age": res_age, "flip": res_flip, "acuity": res_acuity, "_data": data}

    if not all_results:
        logger.error("No results computed — did you run extract_token_attributions.py first?")
        return

    # Save CSV
    csv_path = Path(args.report_dir) / "phase6_linear_probe.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    logger.info("Saved summary CSV → %s", csv_path)

    # Plots
    report = Path(args.report_dir)
    all_data = {c: r["_data"] for c, r in all_results.items()}

    plot_results(all_results, report / "phase6_linear_probe.png")
    plot_roc_curves(all_results, report / "phase6_probe_roc.png")
    plot_age_confidence_shift(all_results, report / "phase6_age_confidence_shift.png")
    plot_cosine_distance(all_data, report / "phase6_cosine_distance.png")

    logger.info("Done.")


if __name__ == "__main__":
    main()
