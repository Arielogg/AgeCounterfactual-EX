#!/usr/bin/env python3
"""
Prepare data for TabCF with CATEGORICAL age groups.

Age categories:
- Young: 18-40  (negative_class — source of counterfactuals)
- Middle: 41-55 (EXCLUDED from training — buffer zone)
- Old: 56+      (target_class — desired counterfactual class)

Pipeline alignment:
- age_group is the BINARY TARGET (1=old, 0=young), NOT a feature.
  This matches the original TABCF design: features → predict target.
- language is EXCLUDED (no age relationship, per project design).
- Numerical features are MinMax-scaled (range [0,1]) so that the VAE
  and the OHE black-box input live in the same numeric range.
- Categorical features are label-encoded for the VAE and one-hot-encoded
  for the black-box classifier.

Output (data/tabcf_age_cat/):
    train.csv, val.csv, test.csv           — raw splits (young + old only)
    holdout_middle.csv                     — middle-aged (excluded)
    info.json                              — TabCF-compatible metadata
    X_num_{train,val,test}.npy             — MinMax-scaled numerics
    X_cat_{train,val,test}.npy             — label-encoded categoricals (no age_group)
    X_ohe_{train,val,test}.npy             — [minmax_num | OHE_cat] for black box
    y_{train,val,test}.npy                 — binary labels: 1=old, 0=young
    holdout_{ami,stroke,si_selfharm,psychosis_agitation}/
        data.csv, X_num.npy, X_cat.npy, X_ohe.npy, y.npy
"""
from __future__ import annotations

import argparse
import json
import os
import re
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, LabelEncoder, OneHotEncoder

# Paths
ED_DIR = "data/mimic-iv-ed-2.2/ed"
HOSP_DIR = "data/mimic-iv-2.2/hosp"
COHORT_DIR = "data/derived"
OUT_DIR = "data/tabcf_age_cat"

# Age group definitions
AGE_YOUNG = (18, 40)   # Young adults  — negative_class
AGE_MIDDLE = (41, 55)  # Middle-aged (excluded from training)
AGE_OLD = (56, 120)    # Older adults  — target_class

# ── Feature definitions ──────────────────────────────────────────────────────
# age_group is the BINARY LABEL (not a feature).
# language is EXCLUDED (no age relationship).
NUMERICAL_COLS = ["temperature", "heartrate", "resprate", "sbp", "dbp"]
DISCRETE_CAT_COLS = ["pain_score", "o2sat"]   # integer-valued → categorical
CATEGORICAL_COLS = [
    "gender", "race", "insurance",
    "marital_status", "arrival_transport",
] + DISCRETE_CAT_COLS

ACUITY_COL = "acuity"   # outcome — kept in CSV, not used as feature
ID_COLS = ["stay_id", "subject_id", "hadm_id"]

# Counterfactual metadata
IMMUTABLE_COLS = ["gender", "race"]
TARGET_CLASS = "old"
NEGATIVE_CLASS = "young"
TOKEN_DIM = 4

# Discrete vital definitions
PAIN_SCORE_RANGE = list(range(0, 11))   # 0–10 (11 categories)
O2SAT_RANGE = list(range(80, 101))      # 80–100 (21 categories)

VITAL_LIMITS = {
    "temperature": (90.0, 110.0),
    "heartrate": (20, 250),
    "resprate": (4, 60),
    "sbp": (50, 300),
    "dbp": (20, 200),
}


# ── Preprocessing helpers ────────────────────────────────────────────────────

def parse_pain_score(pain_str: str) -> float:
    if pd.isna(pain_str):
        return np.nan
    pain_str = str(pain_str).strip().lower()
    if pain_str in ["", "unknown", "unk", "ua", "uta", "unable", "refused", "ref",
                    "critical", "crit", "intubated", "ett", "non-verbal", "nonverbal",
                    "?", "na", "n/a"]:
        return np.nan
    if pain_str in ["none", "denies", "no pain", "0"]:
        return 0.0
    match = re.match(r"^(\d+\.?\d*)", pain_str)
    if match:
        return min(float(match.group(1)), 10.0)
    text_map = {"mild": 3.0, "slight": 2.0, "little": 2.0, "minimal": 1.0,
                "moderate": 5.0, "medium": 5.0, "severe": 8.0, "bad": 7.0,
                "terrible": 9.0, "excruciating": 10.0, "a lot": 7.0, "alot": 7.0,
                "hurts": 5.0}
    for term, score in text_map.items():
        if term in pain_str:
            return score
    return np.nan


def clip_vital_outliers(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col, (low, high) in VITAL_LIMITS.items():
        if col in df.columns:
            mask = (df[col] < low) | (df[col] > high)
            df.loc[mask, col] = np.nan
    for col in ["heartrate", "resprate"]:
        if col in df.columns:
            df[col] = df[col].round()
    return df


def discretize_pain_score(pain: float) -> str:
    if pd.isna(pain):
        return "Unknown"
    return str(int(round(min(max(pain, 0), 10))))


def discretize_o2sat(o2sat: float) -> str:
    if pd.isna(o2sat):
        return "Unknown"
    return str(int(round(min(max(o2sat, 80), 100))))


def assign_age_group(age: float) -> str:
    if pd.isna(age):
        return "Unknown"
    if AGE_YOUNG[0] <= age <= AGE_YOUNG[1]:
        return "young"
    elif AGE_MIDDLE[0] <= age <= AGE_MIDDLE[1]:
        return "middle"
    elif AGE_OLD[0] <= age <= AGE_OLD[1]:
        return "old"
    return "Unknown"


# ── Data loading ─────────────────────────────────────────────────────────────

def load_full_ed_data() -> pd.DataFrame:
    print("Loading full ED data...")
    edstays = pd.read_csv(os.path.join(ED_DIR, "edstays.csv.gz"))
    triage = pd.read_csv(os.path.join(ED_DIR, "triage.csv.gz"))
    patients = pd.read_csv(os.path.join(HOSP_DIR, "patients.csv.gz"))
    admissions = pd.read_csv(os.path.join(HOSP_DIR, "admissions.csv.gz"))

    print(f"  edstays: {len(edstays):,}")
    df = edstays.merge(patients[["subject_id", "anchor_age", "anchor_year"]],
                       on="subject_id", how="left")
    df["intime"] = pd.to_datetime(df["intime"])
    df["visit_year"] = df["intime"].dt.year
    df["age"] = df["anchor_age"] + (df["visit_year"] - df["anchor_year"])
    df = df[df["age"] >= 18].copy()
    df["age_group"] = df["age"].apply(assign_age_group)

    triage_cols = ["stay_id", "temperature", "heartrate", "resprate", "o2sat",
                   "sbp", "dbp", "pain", ACUITY_COL]
    df = df.merge(triage[triage_cols], on="stay_id", how="left")

    df["pain_score_raw"] = df["pain"].apply(parse_pain_score)
    df = df.drop(columns=["pain"])
    df = clip_vital_outliers(df)
    df["pain_score"] = df["pain_score_raw"].apply(discretize_pain_score)
    df["o2sat"] = df["o2sat"].apply(discretize_o2sat)
    df = df.drop(columns=["pain_score_raw"])

    admit_cols = ["hadm_id", "insurance", "marital_status"]
    df = df.merge(admissions[admit_cols], on="hadm_id", how="left")

    keep_cols = ID_COLS + ["age", "age_group"] + NUMERICAL_COLS + CATEGORICAL_COLS + [ACUITY_COL]
    keep_cols = [c for c in keep_cols if c in df.columns]
    df = df[keep_cols].copy()
    print(f"  Full ED data: {len(df):,}")
    return df


def load_train_cohort(path: str) -> pd.DataFrame:
    print(f"Loading train cohort from {path}...")
    df = pd.read_csv(path, low_memory=False)
    print(f"  Rows: {len(df):,}")
    for col in ["pain_score", "o2sat"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()
    keep = ID_COLS + ["age", "age_group"] + NUMERICAL_COLS + CATEGORICAL_COLS + [ACUITY_COL]
    keep = [c for c in keep if c in df.columns]
    df = df[keep].copy()
    print(f"  Full train cohort: {len(df):,}")
    return df


# ── Cleaning ─────────────────────────────────────────────────────────────────

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Valid acuity
    if ACUITY_COL in df.columns:
        df = df[df[ACUITY_COL].notna()].copy()
        df[ACUITY_COL] = df[ACUITY_COL].round().astype(int)
        df = df[df[ACUITY_COL].between(1, 5)].copy()
    # Numerical
    for col in NUMERICAL_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            if col in ["heartrate", "resprate"]:
                df[col] = df[col].round()
    # Categorical
    for col in CATEGORICAL_COLS:
        if col in df.columns:
            df[col] = df[col].fillna("Unknown").astype(str)
    return df


# ── Encoder fitting ───────────────────────────────────────────────────────────

def fit_encoders(train_df: pd.DataFrame) -> dict[str, Any]:
    encoders: dict[str, Any] = {}
    num_cols_present = [c for c in NUMERICAL_COLS if c in train_df.columns]

    # ── MinMaxScaler for numerics ──────────────────────────────────────────
    train_num = train_df[num_cols_present].copy()
    for col in num_cols_present:
        median_val = float(train_num[col].median())
        train_num[col] = train_num[col].fillna(median_val)
        encoders[f"{col}_median"] = median_val

    scaler = MinMaxScaler()
    scaler.fit(train_num)
    encoders["num_scaler"] = scaler
    encoders["num_cols"] = num_cols_present

    # ── LabelEncoder per categorical col ──────────────────────────────────
    cat_cols_present = [c for c in CATEGORICAL_COLS if c in train_df.columns]
    cat_encoders: dict[str, LabelEncoder] = {}
    categories: dict[str, list] = {}

    for col in cat_cols_present:
        le = LabelEncoder()
        if col == "pain_score":
            all_values = [str(i) for i in PAIN_SCORE_RANGE] + ["Unknown"]
        elif col == "o2sat":
            all_values = [str(i) for i in O2SAT_RANGE] + ["Unknown"]
        else:
            all_values = sorted(train_df[col].unique().tolist())
        le.fit(all_values)
        cat_encoders[col] = le
        categories[col] = le.classes_.tolist()

    encoders["cat_encoders"] = cat_encoders
    encoders["cat_cols"] = cat_cols_present
    encoders["categories"] = categories

    # ── OneHotEncoder for the black-box (on string values) ────────────────
    # Fit each column using its predefined/sorted categories so OHE ordering
    # matches the label encoder ordering.
    ohe_categories = [categories[col] for col in cat_cols_present]
    ohe = OneHotEncoder(
        categories=ohe_categories,
        sparse_output=False,
        handle_unknown="ignore",
    )
    ohe.fit(train_df[cat_cols_present].fillna("Unknown").astype(str))
    encoders["ohe"] = ohe

    return encoders


# ── Transformation ────────────────────────────────────────────────────────────

def transform_data(
    df: pd.DataFrame,
    encoders: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns:
        X_num   (MinMax-scaled numerics, float32)
        X_cat   (label-encoded categoricals — no age_group, int64)
        X_ohe   ([minmax_num | OHE_cat], float32) — black-box input
        y       (binary: 1=old, 0=young, int64)
    """
    df = df.copy()

    # Fill numerical NaN with train medians
    for col in encoders["num_cols"]:
        med = encoders.get(f"{col}_median", 0.0)
        df[col] = df[col].fillna(med)

    X_num = encoders["num_scaler"].transform(df[encoders["num_cols"]]).astype(np.float32)

    # Label-encoded categoricals
    X_cat_list = []
    for col in encoders["cat_cols"]:
        le = encoders["cat_encoders"][col]
        col_values = df[col].fillna("Unknown").astype(str)
        unseen_mask = ~col_values.isin(le.classes_)
        if unseen_mask.any():
            col_values[unseen_mask] = "Unknown" if "Unknown" in le.classes_ else le.classes_[0]
        X_cat_list.append(le.transform(col_values))
    X_cat = np.column_stack(X_cat_list).astype(np.int64) if X_cat_list else np.empty((len(df), 0), dtype=np.int64)

    # OHE categoricals (for black-box input)
    cat_str = df[encoders["cat_cols"]].fillna("Unknown").astype(str)
    X_ohe_cat = encoders["ohe"].transform(cat_str).astype(np.float32)
    X_ohe = np.concatenate([X_num, X_ohe_cat], axis=1).astype(np.float32)

    # Binary label: 1=old, 0=young (only old/young in training data)
    y = (df["age_group"] == TARGET_CLASS).astype(np.int64).values

    return X_num, X_cat, X_ohe, y


# ── Info JSON ─────────────────────────────────────────────────────────────────

def create_info_json(encoders: dict, train_size: int) -> dict:
    num_cols = encoders["num_cols"]
    cat_cols = encoders["cat_cols"]

    # column_names = feature cols (no age_group, no acuity)
    column_names = num_cols + cat_cols
    num_col_idx = list(range(len(num_cols)))
    cat_col_idx = list(range(len(num_cols), len(num_cols) + len(cat_cols)))

    # OHE dim
    ohe_num_dim = len(num_cols)
    ohe_cat_dim = sum(len(encoders["categories"][c]) for c in cat_cols)
    ohe_input_dim = ohe_num_dim + ohe_cat_dim

    # Latent space dims (after stripping CLS)
    n_tokens = len(num_cols) + len(cat_cols)   # 12 tokens (5 num + 7 cat)
    z_flat_dim = n_tokens * TOKEN_DIM           # 48

    # Immutable feature positions in flattened z (after CLS strip)
    # Numerical tokens come first, then categorical in order
    immutable_z_dims: list[int] = []
    for imm_col in IMMUTABLE_COLS:
        if imm_col in cat_cols:
            cat_idx = cat_cols.index(imm_col)
            token_idx = len(num_cols) + cat_idx   # position after num tokens
            start = token_idx * TOKEN_DIM
            immutable_z_dims.extend(range(start, start + TOKEN_DIM))

    info = {
        # TabCF-standard fields
        "task_type": "binclass",
        "target_class": TARGET_CLASS,
        "negative_class": NEGATIVE_CLASS,
        "target_col": "age_group",
        "column_names": column_names,
        "num_col_idx": num_col_idx,
        "cat_col_idx": cat_col_idx,
        "immutable": IMMUTABLE_COLS,
        "token_dim": TOKEN_DIM,
        "ohe_input_dim": ohe_input_dim,
        "n_tokens": n_tokens,
        "z_flat_dim": z_flat_dim,
        "immutable_z_dims": immutable_z_dims,

        # VAE architecture fields
        "d_numerical": len(num_cols),
        "categories": [len(encoders["categories"][col]) for col in cat_cols],
        "category_names": encoders["categories"],
        "num_cols": num_cols,
        "cat_cols": cat_cols,

        # Scaler parameters (MinMax)
        "num_scaler_min": encoders["num_scaler"].data_min_.tolist(),
        "num_scaler_scale": encoders["num_scaler"].data_range_.tolist(),
        "num_medians": {col: encoders[f"{col}_median"] for col in num_cols},

        # Dataset metadata
        "train_size": train_size,
        "n_classes": 2,

        # Discrete vital metadata (for EDA)
        "discrete_cat_cols": DISCRETE_CAT_COLS,
        "pain_score_range": PAIN_SCORE_RANGE,
        "o2sat_range": O2SAT_RANGE,
        "age_groups": {
            "young": list(AGE_YOUNG),
            "middle": list(AGE_MIDDLE),
            "old": list(AGE_OLD),
        },
    }
    return info


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default=OUT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pool-file", default="data/derived/pool_with_notes.csv",
                        help="Pool CSV for building test holdouts")
    parser.add_argument("--test-cohort-dir", default="data/derived/test",
                        help="Directory with test cohort CSVs")
    parser.add_argument("--train-cohort", default=None,
                        help="Path to cohort_train.csv (from build_train_cohort.py)")
    parser.add_argument("--undersample-old", action="store_true",
                        help="Undersample old patients to match young count")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # ── Load data ──────────────────────────────────────────────────────────
    if args.train_cohort:
        df = load_train_cohort(args.train_cohort)
    else:
        df = load_full_ed_data()
    df = clean_data(df)

    # ── Age group split ────────────────────────────────────────────────────
    df_young = df[df["age_group"] == "young"].copy()
    df_middle = df[df["age_group"] == "middle"].copy()
    df_old = df[df["age_group"] == "old"].copy()

    print("\nAge group distribution:")
    print(f"  Young (18-40):  {len(df_young):,}")
    print(f"  Middle (41-55): {len(df_middle):,}  (excluded)")
    print(f"  Old (56+):      {len(df_old):,}")

    if args.undersample_old and len(df_old) > len(df_young):
        df_old = df_old.sample(n=len(df_young), random_state=args.seed)
        print(f"\nUndersampled old → {len(df_old):,}")

    # Training pool: young + old only
    df_pool = pd.concat([df_young, df_old], ignore_index=True)
    print(f"\nTraining pool (young + old): {len(df_pool):,}")

    # ── Splits (stratify by acuity) ────────────────────────────────────────
    train_df, temp_df = train_test_split(df_pool, test_size=0.20,
                                          random_state=args.seed,
                                          stratify=df_pool[ACUITY_COL])
    val_df, test_df = train_test_split(temp_df, test_size=0.50,
                                        random_state=args.seed)
    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    print("\nSplits:")
    print(f"  Train: {len(train_df):,}  (young: {(train_df['age_group']=='young').sum():,}, old: {(train_df['age_group']=='old').sum():,})")
    print(f"  Val:   {len(val_df):,}")
    print(f"  Test:  {len(test_df):,}")

    # ── Fit encoders ────────────────────────────────────────────────────────
    print("\nFitting encoders (MinMaxScaler + LabelEncoder + OHE)...")
    encoders = fit_encoders(train_df)

    # ── Transform splits ────────────────────────────────────────────────────
    X_num_train, X_cat_train, X_ohe_train, y_train = transform_data(train_df, encoders)
    X_num_val, X_cat_val, X_ohe_val, y_val = transform_data(val_df, encoders)
    X_num_test, X_cat_test, X_ohe_test, y_test = transform_data(test_df, encoders)

    print(f"\n  X_num shape: {X_num_train.shape}")
    print(f"  X_cat shape: {X_cat_train.shape}")
    print(f"  X_ohe shape: {X_ohe_train.shape}")
    print(f"  y shape:     {y_train.shape}  (old={y_train.sum():,}, young={(y_train==0).sum():,})")

    # ── Save splits ──────────────────────────────────────────────────────────
    print(f"\nSaving to {args.out_dir}...")
    train_df.to_csv(os.path.join(args.out_dir, "train.csv"), index=False)
    val_df.to_csv(os.path.join(args.out_dir, "val.csv"), index=False)
    test_df.to_csv(os.path.join(args.out_dir, "test.csv"), index=False)

    for split, Xn, Xc, Xo, y in [
        ("train", X_num_train, X_cat_train, X_ohe_train, y_train),
        ("val",   X_num_val,   X_cat_val,   X_ohe_val,   y_val),
        ("test",  X_num_test,  X_cat_test,  X_ohe_test,  y_test),
    ]:
        np.save(os.path.join(args.out_dir, f"X_num_{split}.npy"), Xn)
        np.save(os.path.join(args.out_dir, f"X_cat_{split}.npy"), Xc)
        np.save(os.path.join(args.out_dir, f"X_ohe_{split}.npy"), Xo)
        np.save(os.path.join(args.out_dir, f"y_{split}.npy"), y)

    # Middle-aged holdout (excluded from training)
    df_middle.to_csv(os.path.join(args.out_dir, "holdout_middle.csv"), index=False)

    # ── Cohort holdouts ──────────────────────────────────────────────────────
    print("\nSaving cohort holdouts...")
    pool_tabular = None
    needed_cols = set(ID_COLS + ["age", "age_group"] + NUMERICAL_COLS + CATEGORICAL_COLS + [ACUITY_COL])
    if os.path.exists(args.pool_file):
        pool_tabular = pd.read_csv(args.pool_file,
                                   usecols=lambda c: c in needed_cols,
                                   low_memory=False)
        pool_tabular["stay_id"] = pool_tabular["stay_id"].astype(int)
    else:
        print(f"  WARNING: pool file not found at {args.pool_file}; skipping holdouts")

    for cohort_name in ["ami", "stroke", "si_selfharm", "psychosis_agitation"]:
        cohort_csv = os.path.join(args.test_cohort_dir, f"cohort_{cohort_name}.csv")
        if not os.path.exists(cohort_csv):
            print(f"  Skipping {cohort_name}: {cohort_csv} not found")
            continue
        if pool_tabular is None:
            continue

        test_ids = pd.read_csv(cohort_csv, usecols=["stay_id"])["stay_id"].astype(int)
        cohort_df = pool_tabular[pool_tabular["stay_id"].isin(test_ids)].copy()

        # Re-apply discretization (in case pool stored numeric values)
        for col in ["pain_score", "o2sat"]:
            if col in cohort_df.columns:
                fn = discretize_pain_score if col == "pain_score" else discretize_o2sat
                cohort_df[col] = pd.to_numeric(cohort_df[col], errors="coerce").apply(fn)

        cohort_df = clean_data(cohort_df)

        if len(cohort_df) == 0:
            print(f"  {cohort_name}: 0 rows after cleaning — skipping")
            continue

        X_num_c, X_cat_c, X_ohe_c, y_c = transform_data(cohort_df, encoders)

        holdout_dir = os.path.join(args.out_dir, f"holdout_{cohort_name}")
        os.makedirs(holdout_dir, exist_ok=True)
        cohort_df.to_csv(os.path.join(holdout_dir, "data.csv"), index=False)
        np.save(os.path.join(holdout_dir, "X_num.npy"), X_num_c)
        np.save(os.path.join(holdout_dir, "X_cat.npy"), X_cat_c)
        np.save(os.path.join(holdout_dir, "X_ohe.npy"), X_ohe_c)
        np.save(os.path.join(holdout_dir, "y.npy"), y_c)

        young_count = (y_c == 0).sum()
        old_count = (y_c == 1).sum()
        print(f"  {cohort_name}: {len(cohort_df):,} rows (young={young_count:,}, old={old_count:,})")

    # ── Save info.json ───────────────────────────────────────────────────────
    info = create_info_json(encoders, len(train_df))
    with open(os.path.join(args.out_dir, "info.json"), "w") as f:
        json.dump(info, f, indent=2)

    print("\n" + "=" * 60)
    print("Data preparation complete!")
    print(f"  Features: {len(encoders['num_cols'])} numerical + {len(encoders['cat_cols'])} categorical")
    print(f"  OHE input dim: {info['ohe_input_dim']}")
    print(f"  Latent z dim (after CLS strip): {info['z_flat_dim']}")
    print(f"  Immutable z dims: {info['immutable_z_dims']}")
    print(f"Output: {args.out_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
