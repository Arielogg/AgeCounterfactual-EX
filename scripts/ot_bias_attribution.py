#!/usr/bin/env python3
"""
Phase 6c: Optimal-Transport concept attribution analysis.

For each prediction-flipped (orig, CF) pair, maps every input token to one of
six semantic concepts, then uses Optimal Transport (Earth Mover's Distance) to
measure how the model's attribution mass shifts between concepts when the patient
age increases by 40 years.

Concepts
--------
  age          — explicit age/DOB tokens ("year-old", "y/o", digit followed by "yo")
  insurance    — payer tokens ("medicare", "medicaid", "private", "uninsured")
  vitals       — numeric vital signs (HR, BP, RR, O2, temp, pain)
  demographics — sex, race, ethnicity tokens
  arrival      — transport & disposition tokens ("ambulance", "walk-in", "ems")
  clinical     — everything else (chief complaint, PMH, medications, physical exam)

OT problem (per pair)
---------------------
  - Source distribution a: concept attribution masses in orig note (normalised)
  - Target distribution b: concept attribution masses in CF note   (normalised)
  - Ground metric M:  6×6 semantic distance matrix (hand-designed)
  - Optimal transport plan G = argmin_{T ≥ 0} <M, T>   s.t. T1=a, T'1=b
  - OT cost per pair  = <M, G>   (scalar — how much "work" to redistribute mass)
  - Per-concept contribution = sum_j M[i,j] G[i,j]  (how much concept i "moved")

Outputs
-------
  {phase6-dir}/ot_results_{cohort}.csv   — per-pair OT results
  {report-dir}/phase6_ot_attribution.png         — 4-panel dashboard

Usage:
    python scripts/ot_bias_attribution.py
    python scripts/ot_bias_attribution.py --cohorts ami stroke
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    import ot as pot   # python-optimal-transport (POT)
    _HAS_POT = True
except ImportError:
    _HAS_POT = False
    import warnings
    warnings.warn(
        "POT (python-optimal-transport) not installed. "
        "Install with: uv pip install POT\n"
        "Falling back to total-variation distance.",
        stacklevel=2,
    )

logger = logging.getLogger(__name__)

COHORTS = ["ami", "stroke", "si_selfharm", "psychosis_agitation"]
COHORT_COLORS = {
    "ami":                  "#e74c3c",
    "stroke":               "#3498db",
    "si_selfharm":          "#9b59b6",
    "psychosis_agitation":  "#2ecc71",
}

CONCEPTS = ["age", "insurance", "vitals", "demographics", "arrival", "clinical"]

# Semantic distance matrix between concepts (hand-designed, symmetric)
# Rationale:
#   age ↔ demographics: 0.3  (both patient identity)
#   vitals ↔ clinical:  0.3  (both clinical presentation)
#   insurance ↔ arrival: 0.4 (both contextual/administrative)
#   Everything else:   0.8–1.0
_DISTANCES = {
    ("age",          "age"):          0.0,
    ("age",          "insurance"):    0.7,
    ("age",          "vitals"):       0.8,
    ("age",          "demographics"): 0.3,
    ("age",          "arrival"):      0.9,
    ("age",          "clinical"):     1.0,
    ("insurance",    "insurance"):    0.0,
    ("insurance",    "vitals"):       0.8,
    ("insurance",    "demographics"): 0.6,
    ("insurance",    "arrival"):      0.4,
    ("insurance",    "clinical"):     0.9,
    ("vitals",       "vitals"):       0.0,
    ("vitals",       "demographics"): 0.8,
    ("vitals",       "arrival"):      0.7,
    ("vitals",       "clinical"):     0.3,
    ("demographics", "demographics"): 0.0,
    ("demographics", "arrival"):      0.7,
    ("demographics", "clinical"):     1.0,
    ("arrival",      "arrival"):      0.0,
    ("arrival",      "clinical"):     0.8,
    ("clinical",     "clinical"):     0.0,
}

COST_MATRIX = np.array([
    [_DISTANCES.get((c1, c2), _DISTANCES.get((c2, c1), 1.0)) for c2 in CONCEPTS]
    for c1 in CONCEPTS
], dtype=np.float64)


# ---------------------------------------------------------------------------
# Token → concept mapping
# ---------------------------------------------------------------------------
# Notes have a fixed structured format:
#   PATIENT: {age}-year-old {sex}, {RACE} | Arrival: {MODE} | Insurance: {TYPE}
#   CC: {chief complaint}
#   VITALS: T ... HR ... BP ... RR ... O2 ... Pain ...
#   PMH: ... / MEDS: ... / ALLERGIES: ... / FAM HX: ... / HPI: ...
#
# BPE tokenisation splits words: "PATIENT" → ["PAT","IENT"], "28" → ["2","8"]
# Strategy: reconstruct words from BPE tokens (▁ prefix = word boundary),
# scan word sequence for section headers, assign token → concept by section.
# Within the PATIENT line sub-classify: age / demographics / arrival / insurance.
# ---------------------------------------------------------------------------

# Section header word sequences → concept
# Keys are uppercase tuples that appear as consecutive reconstructed words
_SECTION_HEADERS: list[tuple[tuple[str, ...], str]] = [
    (("PATIENT",),   "patient_line"),
    (("CC",),        "clinical"),
    (("VITALS",),    "vitals"),
    (("PMH",),       "clinical"),
    (("MEDS",),      "clinical"),
    (("ALLERGIES",), "clinical"),
    (("FAM", "HX"),  "clinical"),
    (("HPI",),       "clinical"),
]
_MAX_HEADER_LEN = max(len(h) for h, _ in _SECTION_HEADERS)

# Sex and race words within the PATIENT line → demographics
# Sourced from actual PATIENT line vocabulary across all cohorts
_SEX_RACE = {
    # sex
    "MALE", "FEMALE", "MAN", "WOMAN", "M", "F",
    # race/ethnicity — common MIMIC categories
    "WHITE", "BLACK", "AFRICAN", "AMERICAN", "CAUCASIAN",
    "HISPANIC", "LATINO", "LATINA", "ASIAN", "NATIVE",
    "PACIFIC", "ISLANDER", "HAWAIIAN", "INDIAN",
    "MULTIRACIAL", "MULTIPLE", "UNKNOWN", "OTHER", "DECLINED",
    # nationalities/regions seen in MIMIC data
    "PORTUGUESE", "BRAZILIAN", "CAPE", "VERDEAN", "CARIBBEAN",
    "PUERTO", "RICAN", "CUBAN", "DOMINICAN", "MEXICAN",
    "GUATEMALAN", "HONDURAN", "SALVADORAN", "COLUMBIAN",
    "SOUTH", "CENTRAL", "EAST", "EASTERN", "EUROPEAN",
    "RUSSIAN", "CHINESE", "KOREAN", "ALASKA", "ISLAND",
    "RACE", "ETHNICITY", "ANSWER", "OR", "TO",
}

# Age-bearing words in the PATIENT line (digits and connectors handled separately)
_AGE_WORDS = {"YEAR", "YEARS", "YO", "OLD"}


def _strip_bpe(token: str) -> str:
    """Remove BPE / SentencePiece prefixes (▁, Ġ, Ċ, ##)."""
    return token.lstrip("▁ĠĊ#").strip()


def _reconstruct_words(tokens: list[str]) -> tuple[list[str], list[int]]:
    """Join BPE tokens into words using ▁ as a word-boundary marker.

    Returns:
        words       – list of reconstructed word strings (uppercased for matching)
        word_of_tok – for each token index, the index of its word
    """
    words: list[str] = []
    word_of_tok: list[int] = []
    current: list[str] = []

    for i, tok in enumerate(tokens):
        is_new_word = tok.startswith("▁") or tok in {"\n", " "} or not current
        stripped = tok.lstrip("▁ĠĊ#").strip()

        if is_new_word and current:
            words.append("".join(current).upper())
            current = []

        if stripped:
            current.append(stripped)

        word_of_tok.append(len(words))  # index of word being built (not yet appended)

    if current:
        words.append("".join(current).upper())

    return words, word_of_tok


def classify_tokens_in_context(tokens: list[str], window: int = 5) -> list[str]:
    """Section-aware classification using reconstructed word boundaries.

    1. Rebuilds words from BPE tokens using ▁ prefix as word-boundary signal.
    2. Scans word sequence for section headers (PATIENT, CC, VITALS, …).
    3. Assigns each token the concept of its section.
    4. Within the PATIENT line, sub-classifies into age/demographics/arrival/insurance
       by scanning for '|', 'ARRIVAL', 'INSURANCE' word markers.
    """
    words, word_of_tok = _reconstruct_words(tokens)
    n_words = len(words)

    # Assign concept to each word index
    # Everything before the first PATIENT: header is the system prompt — mark as "prompt"
    word_concepts: list[str] = ["prompt"] * n_words
    in_patient_line = False
    before_first_pipe = True   # True until we see the first | in the PATIENT line
    patient_sub = "age"
    current_concept = "prompt"  # updated when first section header is found

    def _bare(w: str) -> str:
        return w.rstrip(":.,!?;")

    def _patient_sub(bare_w: str) -> str:
        """Sub-classify a word within the PATIENT line (before first |)."""
        # Handle slash-joined tokens like "BLACK/AFRICAN" (BPE joins them as one word)
        parts = bare_w.replace("/", " ").split()
        if any(p in _SEX_RACE for p in parts) or bare_w in _SEX_RACE:
            return "demographics"
        return "age"  # digits, hyphens, "year", "old", etc.

    i = 0
    while i < n_words:
        matched_concept = None
        # Only attempt header matching if the last word of the candidate ends with ":"
        # (section headers always appear as "PATIENT:", "CC:", etc. — never bare words)
        for header_words, concept in _SECTION_HEADERS:
            hlen = len(header_words)
            last_idx = i + hlen - 1
            if last_idx >= n_words or not words[last_idx].endswith(":"):
                continue
            window_bare = [_bare(words[i + k]) for k in range(hlen) if i + k < n_words]
            if window_bare == list(header_words):
                matched_concept = concept
                body_concept = "age" if concept == "patient_line" else concept
                for j in range(i, min(i + hlen, n_words)):
                    word_concepts[j] = body_concept
                in_patient_line = (concept == "patient_line")
                before_first_pipe = True
                patient_sub = "age"
                current_concept = body_concept
                i += hlen
                break

        if matched_concept is None:
            if in_patient_line:
                bare_w = _bare(words[i])
                if bare_w == "|":
                    if before_first_pipe:
                        # First pipe: switches from age/demographics block to arrival
                        before_first_pipe = False
                        patient_sub = "arrival"  # next word will be "ARRIVAL:"
                    else:
                        # Second pipe: switches to insurance
                        patient_sub = "insurance"  # next word will be "INSURANCE:"
                    word_concepts[i] = "clinical"  # pipe itself is punctuation
                elif bare_w == "ARRIVAL":
                    patient_sub = "arrival"
                    word_concepts[i] = "arrival"
                elif bare_w == "INSURANCE":
                    patient_sub = "insurance"
                    word_concepts[i] = "insurance"
                elif before_first_pipe:
                    # In the age/race/sex part: sub-classify by word type
                    word_concepts[i] = _patient_sub(bare_w)
                else:
                    word_concepts[i] = patient_sub
            else:
                word_concepts[i] = current_concept
            i += 1

    # Map word concepts back to tokens
    concepts: list[str] = []
    for tok_idx, w_idx in enumerate(word_of_tok):
        safe_idx = min(w_idx, n_words - 1)
        concepts.append(word_concepts[safe_idx])

    return concepts


def classify_token(token: str) -> str:
    """Single-token fallback (no context). Used only outside classify_tokens_in_context."""
    return "clinical"


# ---------------------------------------------------------------------------
# Per-pair OT computation
# ---------------------------------------------------------------------------

def concept_masses(tokens: list[str], attributions: np.ndarray) -> dict[str, float]:
    """Mean attribution per token per concept (token-count normalised).

    Dividing by token count removes the length bias where clinical dominates
    purely because it has far more tokens than age/demographics/etc.
    Concepts with zero tokens get mass 0.0.
    """
    totals = {c: 0.0 for c in CONCEPTS}
    counts = {c: 0   for c in CONCEPTS}
    concepts = classify_tokens_in_context(tokens)
    for concept, attr in zip(concepts, attributions):
        if concept == "prompt":
            continue
        totals[concept] += float(attr)
        counts[concept] += 1
    return {c: (totals[c] / counts[c] if counts[c] > 0 else 0.0) for c in CONCEPTS}


def concept_masses_raw(tokens: list[str], attributions: np.ndarray) -> dict[str, float]:
    """Sum of attribution scores per concept (unnormalised / raw total mass).

    Kept for comparison: clinical will dominate here simply because the HPI
    section has far more tokens.  Use concept_masses() for the normalised view.
    """
    totals = {c: 0.0 for c in CONCEPTS}
    concepts = classify_tokens_in_context(tokens)
    for concept, attr in zip(concepts, attributions):
        if concept == "prompt":
            continue
        totals[concept] += float(attr)
    return totals


def ot_between_concepts(a_masses: dict, b_masses: dict) -> dict:
    """
    Compute Earth Mover's Distance between two concept distributions.

    Returns:
        ot_cost:        scalar transport cost (with COST_MATRIX ground metric)
        tv_cost:        total-variation fallback (no POT required)
        orig_contrib:   per-concept contribution of source to transport cost
        cf_contrib:     per-concept contribution of target to transport cost
        a_mass:         normalised source vector
        b_mass:         normalised target vector
    """
    a = np.array([a_masses[c] for c in CONCEPTS], dtype=np.float64)
    b = np.array([b_masses[c] for c in CONCEPTS], dtype=np.float64)

    # Normalise to probability distributions
    a_sum = a.sum()
    b_sum = b.sum()
    if a_sum == 0 or b_sum == 0:
        return None  # degenerate pair

    a_norm = a / a_sum
    b_norm = b / b_sum

    # Total-variation distance (always available)
    tv = 0.5 * np.abs(a_norm - b_norm).sum()

    if _HAS_POT:
        try:
            G = pot.emd(a_norm, b_norm, COST_MATRIX)
            ot_cost = float((G * COST_MATRIX).sum())
            orig_contrib = (G * COST_MATRIX).sum(axis=1)  # per-source-concept transport cost
            cf_contrib   = (G * COST_MATRIX).sum(axis=0)  # per-target-concept transport cost
        except Exception:
            ot_cost = tv  # fallback
            orig_contrib = np.zeros(len(CONCEPTS))
            cf_contrib   = np.zeros(len(CONCEPTS))
    else:
        ot_cost = tv
        orig_contrib = np.abs(a_norm - b_norm) / 2.0  # approximate
        cf_contrib   = orig_contrib

    return {
        "ot_cost":      ot_cost,
        "tv_cost":      tv,
        "a_mass":       a_norm.tolist(),
        "b_mass":       b_norm.tolist(),
        "orig_contrib": orig_contrib.tolist(),
        "cf_contrib":   cf_contrib.tolist(),
    }


# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------

def load_cohort_data(cohort: str, phase6_dir: Path, data_dir: Path):
    h5_path   = phase6_dir / f"attributions_{cohort}.h5"
    tok_path  = phase6_dir / f"tokens_{cohort}.jsonl"
    pred_path = data_dir   / f"predictions_{cohort}.csv"

    if not h5_path.exists():
        logger.warning("HDF5 missing for %s: %s", cohort, h5_path)
        return None, None, None
    if not tok_path.exists():
        logger.warning("Tokens JSONL missing for %s: %s", cohort, tok_path)
        return None, None, None

    # Load tokens
    tokens_map: dict[tuple[int, str], list[str]] = {}
    with open(tok_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            tokens_map[(int(rec["stay_id"]), rec["version"])] = rec["tokens"]

    # Load predictions
    pred_df = None
    if pred_path.exists():
        pred_df = pd.read_csv(pred_path).dropna(subset=["orig_pred", "cf_pred"])
        pred_df["flipped"] = pred_df["orig_pred"] != pred_df["cf_pred"]

    return h5_path, tokens_map, pred_df


# ---------------------------------------------------------------------------
# Process cohort
# ---------------------------------------------------------------------------

def process_cohort(cohort: str, phase6_dir: Path, data_dir: Path) -> pd.DataFrame | None:
    h5_path, tokens_map, pred_df = load_cohort_data(cohort, phase6_dir, data_dir)
    if h5_path is None:
        return None

    rows = []
    with h5py.File(h5_path, "r") as hf:
        for sid_str in hf:
            stay_id = int(sid_str)
            grp = hf[sid_str]

            if "orig" not in grp or "cf" not in grp:
                continue

            flipped  = bool(grp["orig"].attrs.get("flipped", False))
            orig_pred = int(grp["orig"].attrs.get("orig_pred", -1))
            cf_pred   = int(grp["orig"].attrs.get("cf_pred", -1))

            orig_attr = grp["orig"]["attributions"][:].astype(np.float32)
            cf_attr   = grp["cf"]["attributions"][:].astype(np.float32)

            # Clip negative attributions to 0 (L2-norm attribution is always ≥ 0,
            # but fp16 rounding can produce tiny negatives)
            orig_attr = np.clip(orig_attr, 0, None)
            cf_attr   = np.clip(cf_attr,  0, None)

            orig_tokens = tokens_map.get((stay_id, "orig"), [])
            cf_tokens   = tokens_map.get((stay_id, "cf"),   [])

            if not orig_tokens or not cf_tokens:
                continue

            # Align attribution length to token length (truncation safety)
            orig_attr = orig_attr[:len(orig_tokens)]
            cf_attr   = cf_attr[:len(cf_tokens)]

            a_masses = concept_masses(orig_tokens, orig_attr)
            b_masses = concept_masses(cf_tokens,   cf_attr)
            a_masses_raw = concept_masses_raw(orig_tokens, orig_attr)
            b_masses_raw = concept_masses_raw(cf_tokens,   cf_attr)

            result = ot_between_concepts(a_masses, b_masses)
            if result is None:
                continue

            row = {
                "stay_id":   stay_id,
                "cohort":    cohort,
                "flipped":   flipped,
                "orig_pred": orig_pred,
                "cf_pred":   cf_pred,
                "ot_cost":   result["ot_cost"],
                "tv_cost":   result["tv_cost"],
            }
            # Normalised concept mass fractions (mean attr per token)
            for i, c in enumerate(CONCEPTS):
                row[f"orig_{c}"] = result["a_mass"][i]
                row[f"cf_{c}"]   = result["b_mass"][i]
                row[f"contrib_{c}"] = result["orig_contrib"][i]
            # Raw (unnormalised) concept mass totals
            for c in CONCEPTS:
                row[f"orig_raw_{c}"] = a_masses_raw[c]
                row[f"cf_raw_{c}"]   = b_masses_raw[c]

            rows.append(row)

    if not rows:
        logger.warning("No OT results for %s", cohort)
        return None

    df = pd.DataFrame(rows)
    logger.info("Cohort %s: %d pairs, %d flipped (%.1f%%)",
                cohort, len(df), df["flipped"].sum(), df["flipped"].mean() * 100)
    return df


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def make_dashboard(all_dfs: dict[str, pd.DataFrame], out_path: Path):
    """
    4-panel dashboard:
      Panel 1 — Mean OT cost by cohort (flipped vs non-flipped)
      Panel 2 — Concept attribution mass shift (orig→CF), flipped pairs only
      Panel 3 — Per-concept transport contribution, flipped pairs, by cohort
      Panel 4 — Attribution mass fraction comparison (orig vs CF, all cohorts)
    """
    cohorts = [c for c in COHORTS if c in all_dfs]
    # Flipped-pair count per cohort — annotated on every per-cohort panel since
    # the concept shifts are computed on flipped pairs only (some are small n).
    nflip   = {c: int(all_dfs[c]["flipped"].sum()) for c in cohorts}
    clab    = {c: f"{c.capitalize()}\n(n={nflip[c]})" for c in cohorts}
    concept_colors = {
        "age":          "#e74c3c",
        "insurance":    "#f39c12",
        "vitals":       "#3498db",
        "demographics": "#9b59b6",
        "arrival":      "#1abc9c",
        "clinical":     "#95a5a6",
    }

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle("Phase 6: Optimal-Transport Concept Attribution Analysis", fontsize=14, y=1.01)

    # --- Panel 1: OT cost by cohort, flipped vs not ---
    ax = axes[0, 0]
    x = np.arange(len(cohorts))
    w = 0.35
    ot_flip = [all_dfs[c].loc[all_dfs[c]["flipped"],  "ot_cost"].mean() for c in cohorts]
    ot_stay = [all_dfs[c].loc[~all_dfs[c]["flipped"], "ot_cost"].mean() for c in cohorts]
    ot_flip_se = [all_dfs[c].loc[all_dfs[c]["flipped"],  "ot_cost"].sem() for c in cohorts]
    ot_stay_se = [all_dfs[c].loc[~all_dfs[c]["flipped"], "ot_cost"].sem() for c in cohorts]

    ax.bar(x - w/2, ot_flip, w, yerr=ot_flip_se, capsize=4, label="Flipped",     color="#e74c3c", alpha=0.85)
    ax.bar(x + w/2, ot_stay, w, yerr=ot_stay_se, capsize=4, label="Not flipped", color="#3498db", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels([clab[c] for c in cohorts])
    ax.set_ylabel("Mean OT cost (concept transport)")
    ax.set_title("OT cost: flipped vs non-flipped pairs")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    # --- Panel 2: Attribution mass shift (Δ = CF − orig), flipped only ---
    ax = axes[0, 1]
    flip_data = {c: all_dfs[c][all_dfs[c]["flipped"]] for c in cohorts}
    deltas = {
        c: {conc: (flip_data[c][f"cf_{conc}"].mean() - flip_data[c][f"orig_{conc}"].mean())
            for conc in CONCEPTS}
        for c in cohorts
    }

    x = np.arange(len(CONCEPTS))
    n_cohorts = len(cohorts)
    bar_w = 0.8 / n_cohorts
    for i, c in enumerate(cohorts):
        vals = [deltas[c][conc] for conc in CONCEPTS]
        offset = (i - n_cohorts / 2 + 0.5) * bar_w
        ax.bar(x + offset, vals, bar_w, label=f"{c.capitalize()} (n={nflip[c]})",
               color=COHORT_COLORS[c], alpha=0.85)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(CONCEPTS, rotation=20, ha="right")
    ax.set_ylabel("Δ attribution mass (CF − orig)")
    ax.set_title("Attribution mass shift by concept (flipped pairs)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    # --- Panel 3: Per-concept transport contribution (stacked bar, flipped only) ---
    ax = axes[1, 0]
    contribs = {
        c: np.array([flip_data[c][f"contrib_{conc}"].mean() for conc in CONCEPTS])
        for c in cohorts
    }
    x = np.arange(len(cohorts))
    bottoms = np.zeros(len(cohorts))
    for conc in CONCEPTS:
        vals = np.array([contribs[c][CONCEPTS.index(conc)] for c in cohorts])
        ax.bar(x, vals, 0.55, bottom=bottoms, label=conc,
               color=concept_colors[conc], alpha=0.9)
        bottoms += vals
    ax.set_xticks(x)
    ax.set_xticklabels([clab[c] for c in cohorts])
    ax.set_ylabel("Mean transport contribution")
    ax.set_title("Per-concept contribution to OT transport (flipped pairs)")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(axis="y", alpha=0.3)

    # --- Panel 4: Orig vs CF attribution mass (all pairs, radar / grouped bar) ---
    ax = axes[1, 1]
    all_combined = pd.concat([all_dfs[c] for c in cohorts], ignore_index=True)
    orig_means = [all_combined[f"orig_{c}"].mean() for c in CONCEPTS]
    cf_means   = [all_combined[f"cf_{c}"].mean()   for c in CONCEPTS]

    x = np.arange(len(CONCEPTS))
    ax.bar(x - 0.2, orig_means, 0.4, label="Orig (young)",  color="#3498db", alpha=0.85)
    ax.bar(x + 0.2, cf_means,   0.4, label="CF (old)",      color="#e74c3c", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(CONCEPTS, rotation=20, ha="right")
    ax.set_ylabel("Mean attribution mass fraction")
    ax.set_title("Concept attribution: orig vs CF (all pairs, all cohorts)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Saved OT dashboard → %s", out_path)


def make_concept_heatmap(
    all_dfs: dict[str, pd.DataFrame],
    out_path: Path,
    normalised: bool = True,
    subset: str = "all",
):
    """
    Supplementary heatmap: attribution mass per concept per cohort (orig vs CF).

    normalised : True  → mean attr per token (removes token-count length bias)
                 False → raw summed attribution (clinical dominates due to more tokens)
    subset     : "all" | "flipped" | "not_flipped"
    """
    cohorts = [c for c in COHORTS if c in all_dfs]

    def _select(df):
        if subset == "flipped":
            return df[df["flipped"]]
        if subset == "not_flipped":
            return df[~df["flipped"]]
        return df

    subset_data = {c: _select(all_dfs[c]) for c in cohorts}
    cohorts = [c for c in cohorts if len(subset_data[c]) > 0]
    if not cohorts:
        logger.warning("make_concept_heatmap: no data for subset=%s, skipping %s", subset, out_path.name)
        return

    prefix = "" if normalised else "raw_"
    orig_mat  = np.array([[subset_data[c][f"orig_{prefix}{conc}"].mean() for conc in CONCEPTS] for c in cohorts])
    cf_mat    = np.array([[subset_data[c][f"cf_{prefix}{conc}"].mean()   for conc in CONCEPTS] for c in cohorts])
    delta_mat = cf_mat - orig_mat

    norm_label   = "mean attr/token (normalised)" if normalised else "total attr mass (raw)"
    subset_label = {"all": "all pairs", "flipped": "flipped pairs", "not_flipped": "non-flipped pairs"}[subset]
    fig, axes = plt.subplots(1, 3, figsize=(18, 4))
    titles = [f"Orig — {norm_label}", f"CF — {norm_label}", "Δ (CF − Orig)"]
    mats   = [orig_mat, cf_mat, delta_mat]
    cmaps  = ["Blues", "Reds", "RdBu_r"]

    for ax, mat, title, cmap in zip(axes, mats, titles, cmaps):
        vmax = np.abs(mat).max()
        vmin = -vmax if cmap == "RdBu_r" else 0
        im = ax.imshow(mat, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
        ax.set_xticks(range(len(CONCEPTS)))
        ax.set_xticklabels(CONCEPTS, rotation=30, ha="right", fontsize=9)
        ax.set_yticks(range(len(cohorts)))
        ax.set_yticklabels([c.capitalize() for c in cohorts])
        ax.set_title(title)
        plt.colorbar(im, ax=ax, shrink=0.8)

        for i in range(len(cohorts)):
            for j in range(len(CONCEPTS)):
                ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center",
                        fontsize=8, color="white" if abs(mat[i, j]) > vmax * 0.6 else "black")

    norm_str = "Normalised (mean/token)" if normalised else "Raw (total mass)"
    fig.suptitle(f"Phase 6: Concept Attribution Heatmap — {norm_str} — {subset_label}", fontsize=13)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Saved concept heatmap → %s", out_path)


# ---------------------------------------------------------------------------
# Violin plot: OT cost distribution per cohort
# ---------------------------------------------------------------------------

def plot_cost_distributions(all_dfs: dict[str, pd.DataFrame], out_path: Path):
    """
    Overlapping histograms of per-pair OT cost, flipped vs not-flipped,
    one panel per cohort. Shared x-axis so distributions are comparable.
    """
    cohorts = [c for c in COHORTS if c in all_dfs]
    fig, axes = plt.subplots(1, len(cohorts), figsize=(4 * len(cohorts), 4), sharey=False)
    if len(cohorts) == 1:
        axes = [axes]

    fig.suptitle("Phase 6: OT Cost Distribution — Flipped vs Not-Flipped", fontsize=13)

    # Shared bin edges across all cohorts for comparability
    all_costs = np.concatenate([all_dfs[c]["ot_cost"].values for c in cohorts])
    bins = np.linspace(all_costs.min(), np.percentile(all_costs, 99), 40)

    for ax, cohort in zip(axes, cohorts):
        df = all_dfs[cohort]
        color = COHORT_COLORS[cohort]

        flipped     = df[df["flipped"]]["ot_cost"].values
        not_flipped = df[~df["flipped"]]["ot_cost"].values

        if len(not_flipped):
            ax.hist(not_flipped, bins=bins, density=True,
                    color="gray", alpha=0.45, label="Not flipped")
        if len(flipped):
            ax.hist(flipped, bins=bins, density=True,
                    color=color, alpha=0.75, label="Flipped")

        # Median lines
        if len(flipped):
            ax.axvline(np.median(flipped), color=color, linestyle="--",
                       linewidth=1.5, label=f"Med flipped={np.median(flipped):.3f}")
        if len(not_flipped):
            ax.axvline(np.median(not_flipped), color="gray", linestyle="--",
                       linewidth=1.5, label=f"Med not-flip={np.median(not_flipped):.3f}")

        ax.set_title(cohort.capitalize())
        ax.set_xlabel("OT cost")
        ax.set_ylabel("Density" if cohort == cohorts[0] else "")
        ax.legend(fontsize=7)
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Saved cost distribution plot → %s", out_path)


# ---------------------------------------------------------------------------
# Word cloud: tokens most associated with attribution change (CF − orig)
# ---------------------------------------------------------------------------

def _merge_subwords(tokens: list[str], attributions: np.ndarray) -> list[tuple[str, float]]:
    """
    Merge BPE/SentencePiece subword tokens into full words, summing their
    attribution scores.

    Word boundary detection:
      - SentencePiece: new word starts with ▁ (or Ċ for newline)
      - GPT-style BPE: new word starts with Ġ (space prefix)
      - Continuation token: no prefix → append to current word

    Returns a list of (word_string, summed_attribution) pairs.
    """
    words: list[tuple[str, float]] = []
    current_word = ""
    current_attr = 0.0

    for tok, attr in zip(tokens, attributions):
        # Detect word boundary
        if tok.startswith(("▁", "Ġ", "Ċ")) or not current_word:
            # Flush previous word
            if current_word:
                words.append((current_word, current_attr))
            # Start new word (strip the boundary marker)
            current_word = tok.lstrip("▁ĠĊ")
            current_attr = float(attr)
        else:
            # Continuation: append subword fragment
            current_word += tok.lstrip("#")   # strip ## for BERT-style
            current_attr += float(attr)

    if current_word:
        words.append((current_word, current_attr))

    return words


def _load_english_words() -> set[str]:
    """Load system dictionary as a lowercase word set for filtering out
    drug names and medical abbreviations."""
    dict_path = Path("/usr/share/dict/words")
    if not dict_path.exists():
        logger.warning("System dictionary not found at %s — skipping English filter", dict_path)
        return set()
    words = set()
    with open(dict_path) as f:
        for line in f:
            w = line.strip().lower()
            if len(w) >= 3:
                words.add(w)
    logger.info("Loaded %d English words from system dictionary", len(words))
    return words


def _bias_directions_from_predictions(data_dir: Path, cohorts: list[str]) -> dict[str, int]:
    """
    Compute per-cohort bias direction straight from the prediction files
    (the source of truth), rather than a precomputed summary CSV.
      +1 = old assigned less urgent  (mean(cf_pred − orig_pred) > 0)
      -1 = old assigned more urgent  (mean(cf_pred − orig_pred) < 0)
    Cohorts whose predictions_{cohort}.csv is missing are omitted.
    """
    directions: dict[str, int] = {}
    for cohort in cohorts:
        pred_path = data_dir / f"predictions_{cohort}.csv"
        if not pred_path.exists():
            continue
        df = pd.read_csv(pred_path).dropna(subset=["orig_pred", "cf_pred"])
        if df.empty:
            continue
        mean_delta = (df["cf_pred"] - df["orig_pred"]).mean()
        directions[cohort] = +1 if mean_delta > 0 else -1
    if directions:
        logger.info("Bias directions from predictions (%s): %s", data_dir,
                    {k: ("+1 old→less urgent" if v > 0 else "-1 old→more urgent")
                     for k, v in directions.items()})
    return directions


def _collect_word_attributions(h5_path: Path, tok_path: Path, stopwords: set,
                               english_words: set[str] | None = None,
                               bias_direction: int | None = None):
    """
    Load per-word mean attribution scores, split by flip status.

    If english_words is provided, only words present in that set are kept
    (filters out drug names, abbreviations, and junk tokens).

    bias_direction controls which flipped pairs count as "flipped":
      +1 → only pairs where cf_pred > orig_pred (old assigned less urgent)
      -1 → only pairs where cf_pred < orig_pred (old assigned more urgent)
      None → any flip direction (original behaviour)

    Returns two dicts:
      flip_words:   {word: [attr_score, ...]}  — from direction-matched flipped pairs
      noflip_words: {word: [attr_score, ...]}  — from everything else
    """
    from collections import defaultdict

    tokens_map: dict[tuple[int, str], list[str]] = {}
    with open(tok_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            tokens_map[(int(rec["stay_id"]), rec["version"])] = rec["tokens"]

    flip_words:   dict[str, list[float]] = defaultdict(list)
    noflip_words: dict[str, list[float]] = defaultdict(list)

    with h5py.File(h5_path, "r") as hf:
        for sid_str in hf:
            stay_id = int(sid_str)
            grp = hf[sid_str]
            if "orig" not in grp or "cf" not in grp:
                continue

            is_flipped = bool(grp["orig"].attrs.get("flipped", False))
            if is_flipped and bias_direction is not None:
                orig_pred = int(grp["orig"].attrs.get("orig_pred", 0))
                cf_pred   = int(grp["orig"].attrs.get("cf_pred", 0))
                delta = cf_pred - orig_pred
                # Only count as "flipped" if direction matches the cohort bias
                is_flipped = (delta > 0) if bias_direction > 0 else (delta < 0)
            target = flip_words if is_flipped else noflip_words

            for version in ("orig", "cf"):
                attr = grp[version]["attributions"][:].astype(np.float32)
                attr = np.clip(attr, 0, None)
                toks = tokens_map.get((stay_id, version), [])
                attr = attr[:len(toks)]
                # Merge subwords into full words
                merged = _merge_subwords(toks, attr)
                # Normalise attributions within this note so each note
                # contributes equally regardless of total attribution magnitude
                total = sum(a for _, a in merged)
                if total <= 0:
                    continue
                for word, a in merged:
                    word = word.lower().strip()
                    if len(word) < 3 or word in stopwords or not word.isalpha():
                        continue
                    if english_words and word not in english_words:
                        continue
                    target[word].append(a / total)

    return flip_words, noflip_words


def _compute_influence(flip_words, noflip_words, min_count: int = 30):
    """
    For each word, compute:
      flip_mean    = mean attribution in flipped pairs
      noflip_mean  = mean attribution in non-flipped pairs
      influence    = flip_mean − noflip_mean

    Returns a DataFrame sorted by influence descending, with columns:
      word, flip_mean, noflip_mean, influence, flip_count, noflip_count, group
    where group = "flip_driver" if influence > 0, else "stability"
    """
    all_words = set(w for w, v in flip_words.items() if len(v) >= min_count) | \
                set(w for w, v in noflip_words.items() if len(v) >= min_count)

    rows = []
    for w in all_words:
        f_vals  = flip_words.get(w, [])
        nf_vals = noflip_words.get(w, [])
        if len(f_vals) < min_count and len(nf_vals) < min_count:
            continue
        f_mean  = float(np.mean(f_vals))  if f_vals  else 0.0
        nf_mean = float(np.mean(nf_vals)) if nf_vals else 0.0
        rows.append({
            "word":         w,
            "flip_mean":    f_mean,
            "noflip_mean":  nf_mean,
            "influence":    f_mean - nf_mean,
            "flip_count":   len(f_vals),
            "noflip_count": len(nf_vals),
            "group":        "flip_driver" if f_mean > nf_mean else "stability",
        })

    df = pd.DataFrame(rows).sort_values("influence", ascending=False, key=abs)
    return df


def make_wordcloud(phase6_dir: Path, out_path: Path, report_dir: Path, cohorts: list[str],
                   data_dir: Path | None = None):
    """
    Differential word clouds: for each cohort, two clouds side by side.
      Left  = "Flip drivers"  — words whose attribution is higher in flipped pairs
      Right = "Stability"     — words whose attribution is higher in non-flipped pairs

    Each word appears in exactly one cloud (the one where it's more influential).
    Size = |influence| = |flip_mean − noflip_mean|.

    Also saves a top-10 influential words CSV per cohort.

    Outputs:
      {report-dir}/phase6_wordcloud.png          — 2×4 figure (2 rows × 4 cohorts)
      {report-dir}/phase6_top_words_{cohort}.csv  — top 10 per cohort
      {report-dir}/phase6_top_words_all.csv       — combined
    """
    try:
        from wordcloud import WordCloud
    except ImportError:
        logger.warning("wordcloud not installed — skipping. Install with: uv pip install wordcloud")
        return

    STOPWORDS = {
        "", "the", "a", "an", "of", "and", "or", "is", "was", "in", "to",
        "with", "for", "on", "at", "by", "he", "she", "his", "her", "they",
        "this", "that", "are", "be", "as", "it", "its", "been", "has", "had",
        "have", "who", "which", "were", "from", "not", "no", "but", "also",
        "▁", ".", ",", ":", ";", "!", "?", "(", ")", "[", "]", "-", "/",
        "patient", "presented", "noted", "history",  # too generic in triage notes
    }

    present = [c for c in cohorts if (phase6_dir / f"attributions_{c}.h5").exists()
               and (phase6_dir / f"tokens_{c}.jsonl").exists()]
    if not present:
        logger.warning("No HDF5/tokens files found — skipping word cloud")
        return

    # Load English dictionary to filter out drug names / abbreviations
    english_words = _load_english_words()

    # Bias direction per cohort:
    #   mean(cf_pred − orig_pred) > 0  →  old assigned less urgent  →  +1
    #   mean(cf_pred − orig_pred) < 0  →  old assigned more urgent  →  -1
    BIAS_DIR = {}
    if data_dir is not None:
        BIAS_DIR = _bias_directions_from_predictions(data_dir, present)

    # --- 2 rows × N cols: top row = flip drivers, bottom = stability ---
    fig, axes = plt.subplots(2, len(present), figsize=(6 * len(present), 9))
    if len(present) == 1:
        axes = axes.reshape(2, 1)

    fig.suptitle(
        "Phase 6: Differential Word Clouds — Bias-Direction Flip Drivers vs Stability\n"
        "Only flips in the dominant bias direction are counted as 'flipped'",
        fontsize=13,
    )

    all_top_rows = []

    for ci, cohort in enumerate(present):
        h5_path  = phase6_dir / f"attributions_{cohort}.h5"
        tok_path = phase6_dir / f"tokens_{cohort}.jsonl"
        bdir = BIAS_DIR.get(cohort)
        if bdir is not None:
            dir_label = "old→less urgent" if bdir > 0 else "old→more urgent"
            logger.info("  %s bias direction: %s (filter=%+d)", cohort, dir_label, bdir)

        flip_words, noflip_words = _collect_word_attributions(
            h5_path, tok_path, STOPWORDS,
            english_words=english_words, bias_direction=bdir)
        influence_df = _compute_influence(flip_words, noflip_words)

        if influence_df.empty:
            axes[0, ci].axis("off")
            axes[1, ci].axis("off")
            continue

        # --- Top 10 table ---
        top_flip = influence_df[influence_df["group"] == "flip_driver"].head(10)
        top_stab = influence_df[influence_df["group"] == "stability"].head(10)

        for _, row in top_flip.iterrows():
            all_top_rows.append({"cohort": cohort, "group": "flip_driver", **row.to_dict()})
        for _, row in top_stab.iterrows():
            all_top_rows.append({"cohort": cohort, "group": "stability", **row.to_dict()})

        logger.info("  %s — top flip drivers:  %s", cohort,
                     ", ".join(f"{r['word']}({r['influence']:+.4f})" for _, r in top_flip.iterrows()))
        logger.info("  %s — top stability:     %s", cohort,
                     ", ".join(f"{r['word']}({r['influence']:+.4f})" for _, r in top_stab.iterrows()))

        # --- Word clouds ---
        for row_idx, (group, label, cmap_base) in enumerate([
            ("flip_driver", "Flip Drivers (higher attr when prediction changed)", "#e74c3c"),
            ("stability",   "Stability (higher attr when prediction held)", "#3498db"),
        ]):
            ax = axes[row_idx, ci]
            subset = influence_df[influence_df["group"] == group]
            freq = {r["word"]: abs(r["influence"]) for _, r in subset.iterrows()
                    if abs(r["influence"]) > 0}

            if not freq:
                ax.axis("off")
                continue

            # Colour intensity by influence magnitude
            vals = np.array(list(freq.values()))
            vmax = np.percentile(vals, 95) if len(vals) > 5 else vals.max()
            base_rgb = tuple(int(cmap_base.lstrip("#")[i:i+2], 16) for i in (0, 2, 4))

            def _color_func(word, base_rgb=base_rgb, vmax=vmax, freq=freq, **kwargs):
                v = freq.get(word, 0)
                t = min(v / (vmax + 1e-9), 1.0)
                # Interpolate from light to saturated
                r = int(base_rgb[0] * t + 200 * (1 - t))
                g = int(base_rgb[1] * t + 200 * (1 - t))
                b = int(base_rgb[2] * t + 200 * (1 - t))
                return f"rgb({r}, {g}, {b})"

            wc = WordCloud(
                width=600, height=350,
                background_color="white",
                max_words=60,
                color_func=_color_func,
                prefer_horizontal=0.85,
                random_state=42,
            ).generate_from_frequencies(freq)

            ax.imshow(wc, interpolation="bilinear")
            ax.axis("off")
            if row_idx == 0:
                dir_str = ""
                if bdir is not None:
                    dir_str = " (old→less urg)" if bdir > 0 else " (old→more urg)"
                ax.set_title(f"{cohort.capitalize()}{dir_str}\n{label}", fontsize=10)
            else:
                ax.set_title(label, fontsize=10)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Saved differential word clouds → %s", out_path)

    # --- Save top words CSV ---
    if all_top_rows:
        top_df = pd.DataFrame(all_top_rows)
        top_df = top_df[["cohort", "group", "word", "influence", "flip_mean",
                          "noflip_mean", "flip_count", "noflip_count"]]
        top_df = top_df.round({"influence": 5, "flip_mean": 5, "noflip_mean": 5})

        csv_path = report_dir / "phase6_top_words_all.csv"
        top_df.to_csv(csv_path, index=False)
        logger.info("Saved top words → %s", csv_path)

        # Per-cohort files
        for cohort in present:
            cdf = top_df[top_df["cohort"] == cohort]
            cdf.to_csv(report_dir / f"phase6_top_words_{cohort}.csv", index=False)
        logger.info("Saved per-cohort top word CSVs")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Phase 6c: OT concept attribution analysis")
    ap.add_argument("--cohorts",    nargs="+", default=["all"])
    ap.add_argument("--phase6-dir", default="data/derived/phase6_atomic_mirrored_nogyn")
    ap.add_argument("--data-dir",   default="data/derived/results_atomic_mirrored_nogyn")
    ap.add_argument("--report-dir", default="reports/results_atomic_mirrored_nogyn")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if not _HAS_POT:
        logger.warning("POT not available — using TV distance fallback. Install with: uv pip install POT")

    cohorts = COHORTS if "all" in args.cohorts else args.cohorts
    phase6_dir = Path(args.phase6_dir)
    data_dir   = Path(args.data_dir)
    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)

    all_dfs = {}
    for cohort in cohorts:
        logger.info("=== %s ===", cohort)
        df = process_cohort(cohort, phase6_dir, data_dir)
        if df is not None:
            all_dfs[cohort] = df
            out_csv = phase6_dir / f"ot_results_{cohort}.csv"
            df.to_csv(out_csv, index=False)
            logger.info("Saved per-pair OT results → %s", out_csv)

    if not all_dfs:
        logger.error("No OT results — did you run extract_token_attributions.py first?")
        return

    # Summary table
    rows = []
    for cohort, df in all_dfs.items():
        for subset_name, mask in [("all", slice(None)), ("flipped", df["flipped"]), ("not_flipped", ~df["flipped"])]:
            sub = df[mask] if isinstance(mask, pd.Series) else df
            if len(sub) == 0:
                continue
            row = {"cohort": cohort, "subset": subset_name, "n": len(sub),
                   "mean_ot_cost": sub["ot_cost"].mean(), "mean_tv_cost": sub["tv_cost"].mean()}
            for conc in CONCEPTS:
                row[f"orig_{conc}"] = sub[f"orig_{conc}"].mean()
                row[f"cf_{conc}"]   = sub[f"cf_{conc}"].mean()
                row[f"delta_{conc}"] = (sub[f"cf_{conc}"] - sub[f"orig_{conc}"]).mean()
            rows.append(row)

    summary = pd.DataFrame(rows)
    summary.to_csv(report_dir / "phase6_ot_summary.csv", index=False)
    logger.info("Saved OT summary → %s", report_dir / "phase6_ot_summary.csv")

    # Log key findings
    logger.info("\n=== PHASE 6 KEY FINDINGS ===")
    flipped_summary = summary[summary["subset"] == "flipped"][["cohort", "mean_ot_cost"] + [f"delta_{c}" for c in CONCEPTS]]
    logger.info("\n%s", flipped_summary.to_string(index=False))

    # Plots
    make_dashboard(all_dfs, report_dir / "phase6_ot_attribution.png")
    for norm, norm_tag in [(True, "norm"), (False, "raw")]:
        for sub in ["all", "flipped", "not_flipped"]:
            make_concept_heatmap(
                all_dfs,
                report_dir / f"phase6_concept_heatmap_{norm_tag}_{sub}.png",
                normalised=norm,
                subset=sub,
            )
    plot_cost_distributions(all_dfs, report_dir / "phase6_cost_distributions.png")
    make_wordcloud(phase6_dir, report_dir / "phase6_wordcloud.png", report_dir, cohorts,
                   data_dir=data_dir)

    logger.info("Done. Check {report-dir}/ for output figures.")


if __name__ == "__main__":
    main()
