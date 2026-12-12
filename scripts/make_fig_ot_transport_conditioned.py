#!/usr/bin/env python3
"""
OT transport-map scatter — condition-matched real old patients (De Lara et al. Figure 3 style).

The "real old" (blue) group is drawn from the same condition cohort
(AMI / Stroke / SI / Psychosis). Old cohorts are built by running:
  python scripts/build_cohorts.py --min-age 56 --max-age 100 \\
      --out-dir data/derived/test_old

Output: figures/ot_transport_map_conditioned.png
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

COHORTS = ["ami", "stroke", "si_selfharm", "psychosis_agitation"]
COHORT_LABELS = {
    "ami":                 "AMI",
    "stroke":              "Stroke / TIA",
    "si_selfharm":         "SI / Self-harm",
    "psychosis_agitation": "Psychosis / Agit.",
}

CONTINUOUS  = ["temperature", "heartrate", "resprate", "sbp", "dbp", "pain_score", "o2sat"]
CATEGORICAL = ["insurance", "marital_status", "arrival_transport"]
ALL_FEATS   = CONTINUOUS + CATEGORICAL

N_SAMPLE   = 400
ALPHA_LINE = 0.07
LW_LINE    = 0.45

C_YOUNG = "#e05252"
C_OLD   = "#5b8dd9"
C_CF    = "#42b883"


def extract_group(cf_df: pd.DataFrame, suffix: str, age_vals: np.ndarray) -> pd.DataFrame:
    rows: dict = {"age": age_vals}
    for c in CONTINUOUS:
        rows[c] = pd.to_numeric(cf_df[f"{c}_{suffix}"], errors="coerce").values
    for c in CATEGORICAL:
        rows[c] = cf_df[f"{c}_{suffix}"].values
    return pd.DataFrame(rows)


def condition_old_rows(
    old_cohort_path: Path,
    pool: pd.DataFrame,
    n: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Load old condition-specific patients and join pool for triage features."""
    old = pd.read_csv(old_cohort_path, usecols=["stay_id"])
    merged = old.merge(pool, on="stay_id", how="inner")
    for c in CONTINUOUS:
        merged[c] = pd.to_numeric(merged[c], errors="coerce")
    merged = merged.dropna(subset=CATEGORICAL).reset_index(drop=True)
    idx = rng.choice(len(merged), size=min(n, len(merged)), replace=False)
    return merged.iloc[idx][["age"] + ALL_FEATS].reset_index(drop=True)


def to_numeric_matrix(frames: list[pd.DataFrame]) -> tuple[np.ndarray, list[int]]:
    combined  = pd.concat(frames, ignore_index=True)
    split_at  = np.cumsum([len(f) for f in frames]).tolist()
    dummies   = pd.get_dummies(combined[CATEGORICAL], drop_first=False)
    numeric   = pd.concat([combined[["age"] + CONTINUOUS], dummies], axis=1)
    matrix    = numeric.values.astype(float)
    col_medians = np.nanmedian(matrix, axis=0)
    nans = np.where(np.isnan(matrix))
    matrix[nans] = np.take(col_medians, nans[1])
    return matrix, split_at[:-1]


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--complete-stays", default=None,
                    help="CSV with a 'stay_id' column; restricts the young/CF cloud to "
                         "vitals-complete pairs (matches the analysis scope)")
    ap.add_argument("--out", default="figures/ot_transport_map_conditioned.png")
    ap.add_argument("--cohort", default=None, choices=COHORTS,
                    help="If set, render a single, larger single-panel figure for just "
                         "this cohort instead of the 2x2 grid of all four.")
    args = ap.parse_args()

    test_dir     = Path("data/derived/test")
    test_old_dir = Path("data/derived/test_old")
    pool_path    = Path("data/derived/pool_with_notes.csv")
    out_path     = Path(args.out)

    complete_ids = None
    if args.complete_stays:
        complete_ids = set(pd.read_csv(args.complete_stays)["stay_id"].astype(int))
        print(f"Restricting young/CF cloud to {len(complete_ids):,} vitals-complete stays")

    print("Loading pool for triage feature join…")
    pool = pd.read_csv(pool_path, usecols=["stay_id", "age"] + ALL_FEATS)

    rng = np.random.default_rng(42)

    cohorts_to_plot = [args.cohort] if args.cohort else COHORTS
    single = args.cohort is not None

    if single:
        fig, ax_single = plt.subplots(figsize=(7.5, 6.2))
        axes = [ax_single]
    else:
        fig, axes = plt.subplots(2, 2, figsize=(13, 10))
        axes = axes.flatten()

    for idx, cohort in enumerate(cohorts_to_plot):
        ax = axes[idx]
        cf_path  = test_dir     / f"counterfactuals_tabcf_{cohort}.csv"
        old_path = test_old_dir / f"cohort_{cohort}.csv"

        if not cf_path.exists() or not old_path.exists():
            ax.text(0.5, 0.5, f"{cohort}\nfile missing",
                    ha="center", va="center", transform=ax.transAxes)
            continue

        cf_df = pd.read_csv(cf_path)
        if complete_ids is not None and "stay_id" in cf_df.columns:
            before = len(cf_df)
            cf_df = cf_df[cf_df["stay_id"].astype(int).isin(complete_ids)].reset_index(drop=True)
            print(f"{cohort}: {len(cf_df)} young pairs (vitals-complete, from {before})")
        else:
            print(f"{cohort}: {len(cf_df)} young pairs")

        if len(cf_df) > N_SAMPLE:
            cf_df = cf_df.sample(N_SAMPLE, random_state=42).reset_index(drop=True)
        n = len(cf_df)

        young_rows = extract_group(cf_df, "original", cf_df["age_original"].values)
        cf_rows    = extract_group(cf_df, "cf",       cf_df["age_original"].values + 25)
        old_rows   = condition_old_rows(old_path, pool, n, rng)
        print(f"  → {len(old_rows)} condition-matched old patients")

        matrix, (split_cf, split_old) = to_numeric_matrix([young_rows, cf_rows, old_rows])
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(matrix)
        pca = PCA(n_components=2, random_state=42)
        X2d = pca.fit_transform(X_scaled)

        pts_young = X2d[:split_cf]
        pts_cf    = X2d[split_cf:split_old]
        pts_old   = X2d[split_old:]
        var = pca.explained_variance_ratio_

        pt_size   = 26 if single else 14
        line_alpha = ALPHA_LINE * 1.8 if single else ALPHA_LINE
        for i in range(n):
            ax.plot([pts_young[i, 0], pts_cf[i, 0]],
                    [pts_young[i, 1], pts_cf[i, 1]],
                    color="#888888", alpha=line_alpha, lw=LW_LINE, zorder=1)

        ax.scatter(pts_old[:, 0],   pts_old[:, 1],   c=C_OLD,   s=pt_size, alpha=0.50,
                   zorder=2, label="Real aged (same condition)", linewidths=0)
        ax.scatter(pts_cf[:, 0],    pts_cf[:, 1],    c=C_CF,    s=pt_size, alpha=0.75,
                   zorder=3, label="Generated aged (CF)",        linewidths=0)
        ax.scatter(pts_young[:, 0], pts_young[:, 1], c=C_YOUNG, s=pt_size, alpha=0.75,
                   zorder=4, label="Original (source)",          linewidths=0)

        title_fs, label_fs, tick_fs = (14, 11, 9.5) if single else (12, 8, 7.5)
        ax.set_title(COHORT_LABELS[cohort], fontsize=title_fs, fontweight="bold", pad=8)
        ax.set_xlabel(f"PC 1  ({var[0]:.1%} var.)", fontsize=label_fs)
        ax.set_ylabel(f"PC 2  ({var[1]:.1%} var.)", fontsize=label_fs)
        ax.tick_params(labelsize=tick_fs)
        ax.grid(alpha=0.14, lw=0.5)

        if idx == 0:
            ax.legend(fontsize=(10 if single else 8), loc="upper right", framealpha=0.88,
                      markerscale=(2.2 if single else 1.8), handletextpad=0.4)

        if single:
            ax.text(0.44, 0.46, "ageing\nintervention", transform=ax.transAxes,
                    fontsize=8.5, color="#333333", ha="center", va="center",
                    style="italic")

    plt.tight_layout(h_pad=3.0, w_pad=2.5)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved → {out_path}")


if __name__ == "__main__":
    import os
    os.chdir(Path(__file__).parent.parent)
    main()
