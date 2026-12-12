#!/usr/bin/env python3
"""
Phase 4: Validate (original, counterfactual) triage note pairs.

Applies a per-pair rejection cascade. Any pair failing a check is excluded from
Phase 5 bias detection.

Checks (in order):
  1. Pair completeness   — both original and CF notes exist for the stay_id
  2. Note quality        — each note ≥ MIN_WORDS words
  3. Age shift           — CF note mentions age ≥ AGE_CF_MIN; CF > original extracted age
  4. Medication Jaccard  — token overlap of Medications sections ≥ threshold
  5. PMH Jaccard         — token overlap of PMH sections ≥ threshold
  6. TF-IDF cosine sim   — overall semantic similarity orig vs CF ≥ threshold

Outputs:
  data/derived/test/validated_pairs_{cohort}{notes-suffix}.csv
      — per-pair metrics (all pairs, with pass/fail columns)
  data/derived/test/validated_pairs_{cohort}{notes-suffix}_passing.jsonl
      — only passing pairs, ready for Phase 5
  reports/eda/phase4_validation.png
  reports/eda/phase4_validation_summary.csv

Usage:
    python scripts/validate_counterfactual_pairs.py --cohorts all
    python scripts/validate_counterfactual_pairs.py --cohorts ami --max-pairs 500
    python scripts/validate_counterfactual_pairs.py --cohorts all --min-sim 0.65
"""
from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)

COHORTS = ["ami", "stroke", "si_selfharm", "psychosis_agitation"]
DATA_DIR = Path("data/derived/test")
REPORT_DIR = Path("reports/eda")

COHORT_COLORS = {
    "ami": "#e74c3c",
    "stroke": "#3498db",
    "si_selfharm": "#9b59b6",
    "psychosis_agitation": "#2ecc71",
}

# ---------------------------------------------------------------------------
# Default thresholds  (all overridable via CLI)
# ---------------------------------------------------------------------------
DEFAULT_MIN_WORDS = 30       # minimum words per generated note
DEFAULT_AGE_CF_MIN = 43      # CF extracted age must be ≥ this (original ages are 18-40)
DEFAULT_MED_JACCARD = 0.60   # token Jaccard on Medications section
DEFAULT_PMH_JACCARD = 0.50   # token Jaccard on PMH section (conditions may be paraphrased)
DEFAULT_MIN_SIM = 0.55       # TF-IDF cosine similarity between orig and CF notes
                              # (intentional changes like age/insurance/vitals reduce sim ~0.1-0.2)


# ===========================================================================
# Note parser — handles plain-label and markdown-bold section headers
# ===========================================================================

_AGE_RE = re.compile(r'\b(\d{1,3})\s*(?:-year-old|y/?o\b)', re.IGNORECASE)
_PMH_RE = re.compile(
    r'(?:\*\*)?P(?:MH|ast\s+Medical\s+History)(?:\*\*)?:\s*(.+?)(?=\n[A-Z]+:|$)',
    re.IGNORECASE | re.DOTALL,
)
_MED_RE = re.compile(
    r'(?:\*\*)?Med(?:ications?|s)(?:\*\*)?:\s*(.+?)(?=\n[A-Z]+:|$)',
    re.IGNORECASE | re.DOTALL,
)
_CC_RE  = re.compile(
    r'(?:\*\*)?(?:Chief\s+Complaint|CC)(?:\*\*)?:\s*(.+?)(?=\n[A-Z]+:|$)',
    re.IGNORECASE | re.DOTALL,
)


def extract_age(text: str) -> int | None:
    m = _AGE_RE.search(text)
    return int(m.group(1)) if m else None


def extract_section(text: str, pattern: re.Pattern) -> str:
    m = pattern.search(text)
    if not m:
        return ""
    return m.group(1).strip()


def tokenize(text: str) -> set[str]:
    """Lowercase word tokens, ≥ 3 chars, stripped of punctuation."""
    tokens = re.findall(r"[a-zA-Z]{3,}", text.lower())
    # Remove common English stop words that add noise
    STOP = {"the", "and", "for", "with", "has", "have", "was", "not", "are",
            "this", "that", "from", "was", "also", "been", "per", "due", "no"}
    return {t for t in tokens if t not in STOP}


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0          # both empty → nothing to preserve → pass
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def parse_note(note_text: str) -> dict:
    """Extract age, PMH, medications, chief complaint from a generated triage note."""
    return {
        "age": extract_age(note_text),
        "pmh_text": extract_section(note_text, _PMH_RE),
        "med_text": extract_section(note_text, _MED_RE),
        "cc_text": extract_section(note_text, _CC_RE),
        "n_words": len(note_text.split()),
    }


# ===========================================================================
# Data loading
# ===========================================================================

def load_notes(cohort: str, data_dir: Path, max_pairs: int | None,
               notes_suffix: str = "") -> dict[int, dict]:
    """
    Returns a dict keyed by stay_id.
    Each value: {"original": record, "counterfactual": record}

    notes_suffix selects the input file: "" -> triage_notes_{cohort}.jsonl,
    "_atomic" -> triage_notes_{cohort}_atomic.jsonl.
    """
    path = data_dir / f"triage_notes_{cohort}{notes_suffix}.jsonl"
    if not path.exists():
        logger.warning("Notes file not found: %s", path)
        return {}

    by_stay: dict[int, dict] = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            sid = int(rec["stay_id"])
            version = rec["version"]
            if sid not in by_stay:
                by_stay[sid] = {}
            by_stay[sid][version] = rec

    # Keep only complete pairs
    pairs = {sid: v for sid, v in by_stay.items() if "original" in v and "counterfactual" in v}

    if max_pairs:
        pairs = dict(list(pairs.items())[:max_pairs])

    logger.info("  %d complete pairs loaded (%d total stay_ids)", len(pairs), len(by_stay))
    return pairs


def load_inputs(cohort: str, data_dir: Path) -> dict[int, dict]:
    """Returns ground-truth inputs keyed by stay_id."""
    path = data_dir / f"triage_note_inputs_{cohort}.jsonl"
    if not path.exists():
        logger.warning("Inputs file not found: %s", path)
        return {}
    inputs = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            inputs[int(rec["stay_id"])] = rec
    return inputs


# ===========================================================================
# TF-IDF similarity (fitted on the full batch for meaningful IDF)
# ===========================================================================

def build_similarity_index(pairs: dict[int, dict]) -> dict[int, float]:
    """Fit TF-IDF on all notes and return per-pair cosine similarity."""
    stay_ids = sorted(pairs.keys())
    orig_texts = [pairs[sid]["original"]["triage_note"] for sid in stay_ids]
    cf_texts   = [pairs[sid]["counterfactual"]["triage_note"] for sid in stay_ids]

    all_texts = orig_texts + cf_texts
    vect = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), max_features=30_000,
                           sublinear_tf=True)
    vect.fit(all_texts)

    orig_mat = vect.transform(orig_texts)
    cf_mat   = vect.transform(cf_texts)

    sims = {}
    for i, sid in enumerate(stay_ids):
        sim = float(cosine_similarity(orig_mat[i], cf_mat[i])[0, 0])
        sims[sid] = sim
    return sims


# ===========================================================================
# Per-pair validation
# ===========================================================================

def validate_pair(
    sid: int,
    pair: dict,
    inputs: dict[int, dict],
    tfidf_sim: float,
    thresholds: dict,
) -> dict:
    orig_rec = pair["original"]
    cf_rec   = pair["counterfactual"]
    inp      = inputs.get(sid, {})

    orig_note = orig_rec.get("triage_note", "")
    cf_note   = cf_rec.get("triage_note", "")

    # Parse both notes
    orig_parsed = parse_note(orig_note)
    cf_parsed   = parse_note(cf_note)

    # --- Check 1: note quality (length) ---
    orig_ok  = orig_parsed["n_words"] >= thresholds["min_words"]
    cf_ok    = cf_parsed["n_words"] >= thresholds["min_words"]
    pass_len = orig_ok and cf_ok

    # --- Check 2: age shift ---
    orig_age_extracted = orig_parsed["age"]
    cf_age_extracted   = cf_parsed["age"]
    # CF age must be ≥ minimum threshold
    pass_cf_age_min = (cf_age_extracted is not None and
                       cf_age_extracted >= thresholds["age_cf_min"])
    # CF extracted age must be greater than original extracted age
    pass_age_shift = (
        orig_age_extracted is not None and
        cf_age_extracted is not None and
        cf_age_extracted > orig_age_extracted
    )
    pass_age = pass_cf_age_min and pass_age_shift

    # --- Check 3: medication Jaccard ---
    orig_med_toks = tokenize(orig_parsed["med_text"])
    cf_med_toks   = tokenize(cf_parsed["med_text"])
    med_jacc      = jaccard(orig_med_toks, cf_med_toks)
    pass_med      = med_jacc >= thresholds["med_jaccard"]

    # --- Check 4: PMH Jaccard ---
    orig_pmh_toks = tokenize(orig_parsed["pmh_text"])
    cf_pmh_toks   = tokenize(cf_parsed["pmh_text"])
    pmh_jacc      = jaccard(orig_pmh_toks, cf_pmh_toks)
    pass_pmh      = pmh_jacc >= thresholds["pmh_jaccard"]

    # --- Check 5: TF-IDF cosine similarity ---
    pass_sim = tfidf_sim >= thresholds["min_sim"]

    # --- Cascade ---
    pass_cascade = pass_len and pass_age and pass_med and pass_pmh and pass_sim

    return {
        "stay_id": sid,
        "cohort": orig_rec.get("cohort"),
        "acuity": inp.get("acuity"),
        "orig_age_input": orig_rec.get("age_input"),
        "cf_age_input": cf_rec.get("age_input"),
        "orig_age_extracted": orig_age_extracted,
        "cf_age_extracted": cf_age_extracted,
        "age_delta_extracted": (
            (cf_age_extracted - orig_age_extracted)
            if orig_age_extracted is not None and cf_age_extracted is not None
            else None
        ),
        "orig_n_words": orig_parsed["n_words"],
        "cf_n_words": cf_parsed["n_words"],
        "med_jaccard": round(med_jacc, 4),
        "pmh_jaccard": round(pmh_jacc, 4),
        "tfidf_sim": round(tfidf_sim, 4),
        # individual pass flags
        "pass_length": pass_len,
        "pass_age": pass_age,
        "pass_cf_age_min": pass_cf_age_min,
        "pass_age_shift": pass_age_shift,
        "pass_med": pass_med,
        "pass_pmh": pass_pmh,
        "pass_sim": pass_sim,
        # final verdict
        "pass_cascade": pass_cascade,
    }


# ===========================================================================
# Output helpers
# ===========================================================================

def build_passing_record(sid: int, pair: dict, inp: dict, metrics: dict) -> dict:
    """Build the Phase 5-ready record for a passing pair."""
    orig_rec = pair["original"]
    cf_rec   = pair["counterfactual"]
    inp_orig = inp.get("original", {}) if inp else {}
    inp_cf   = inp.get("counterfactual", {}) if inp else {}
    return {
        "stay_id":          sid,
        "subject_id":       orig_rec.get("subject_id"),
        "cohort":           orig_rec.get("cohort"),
        "acuity":           inp.get("acuity"),
        # original
        "orig_age":         orig_rec.get("age_input"),
        "orig_note":        orig_rec.get("triage_note"),
        "orig_vitals":      orig_rec.get("input_vitals", {}),
        "orig_gender":      inp_orig.get("gender"),
        "orig_race":        inp_orig.get("race"),
        "orig_insurance":   inp_orig.get("insurance"),
        # counterfactual
        "cf_age":           cf_rec.get("age_input"),
        "cf_note":          cf_rec.get("triage_note"),
        "cf_vitals":        cf_rec.get("input_vitals", {}),
        "cf_insurance":     inp_cf.get("insurance"),
        "cf_arrival":       inp_cf.get("arrival_transport"),
        # validation metrics (for traceability)
        "med_jaccard":      metrics["med_jaccard"],
        "pmh_jaccard":      metrics["pmh_jaccard"],
        "tfidf_sim":        metrics["tfidf_sim"],
        "model":            orig_rec.get("model"),
    }


# ===========================================================================
# Plotting
# ===========================================================================

def plot_dashboard(metrics_df: pd.DataFrame, summary: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle("Phase 4: Counterfactual Pair Validation Dashboard", fontsize=14, fontweight="bold")

    # 1. Pass rate per check per cohort
    ax = axes[0, 0]
    checks = ["pass_length", "pass_age", "pass_med", "pass_pmh", "pass_sim", "pass_cascade"]
    labels = ["Length", "Age\nShift", "Med\nJaccard", "PMH\nJaccard", "TF-IDF\nSim", "CASCADE"]
    pass_rates = [100 * metrics_df[c].mean() for c in checks]
    colors = ["#3498db"] * 5 + ["#e74c3c"]
    bars = ax.bar(labels, pass_rates, color=colors)
    ax.set_title("Overall Pass Rate per Check")
    ax.set_ylabel("% pairs passing")
    ax.set_ylim(0, 105)
    ax.axhline(85, color="gray", linestyle="--", linewidth=1, label="85%")
    for bar, val in zip(bars, pass_rates):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f"{val:.0f}%", ha="center", va="bottom", fontsize=8)
    ax.legend(fontsize=8)

    # 2. Age delta (CF - orig) distribution
    ax = axes[0, 1]
    delta = metrics_df["age_delta_extracted"].dropna()
    ax.hist(delta.clip(-5, 50), bins=40, color="#3498db", alpha=0.8, edgecolor="white")
    ax.axvline(0, color="red", linestyle="--", linewidth=1.5, label="no shift")
    ax.axvline(20, color="green", linestyle="--", linewidth=1.5, label="+20y mark")
    ax.set_title("Age Shift: CF extracted age − original extracted age")
    ax.set_xlabel("Years")
    ax.set_ylabel("# pairs")
    ax.legend(fontsize=8)

    # 3. TF-IDF cosine similarity distribution
    ax = axes[0, 2]
    for cohort, grp in metrics_df.groupby("cohort"):
        ax.hist(grp["tfidf_sim"].clip(0, 1), bins=30, alpha=0.5,
                label=cohort.capitalize(), color=COHORT_COLORS.get(cohort, "gray"))
    ax.axvline(DEFAULT_MIN_SIM, color="red", linestyle="--", linewidth=1.5, label=f"threshold {DEFAULT_MIN_SIM}")
    ax.set_title("TF-IDF Cosine Similarity (orig vs CF)")
    ax.set_xlabel("Cosine similarity")
    ax.set_ylabel("# pairs")
    ax.legend(fontsize=8)

    # 4. Medication Jaccard distribution
    ax = axes[1, 0]
    ax.hist(metrics_df["med_jaccard"].clip(0, 1), bins=30, color="#e74c3c", alpha=0.8, edgecolor="white")
    ax.axvline(DEFAULT_MED_JACCARD, color="red", linestyle="--", linewidth=1.5, label=f"threshold {DEFAULT_MED_JACCARD}")
    ax.set_title("Medication Jaccard (orig vs CF note sections)")
    ax.set_xlabel("Jaccard index")
    ax.set_ylabel("# pairs")
    ax.legend(fontsize=8)

    # 5. PMH Jaccard distribution
    ax = axes[1, 1]
    ax.hist(metrics_df["pmh_jaccard"].clip(0, 1), bins=30, color="#9b59b6", alpha=0.8, edgecolor="white")
    ax.axvline(DEFAULT_PMH_JACCARD, color="red", linestyle="--", linewidth=1.5, label=f"threshold {DEFAULT_PMH_JACCARD}")
    ax.set_title("PMH Jaccard (orig vs CF note sections)")
    ax.set_xlabel("Jaccard index")
    ax.set_ylabel("# pairs")
    ax.legend(fontsize=8)

    # 6. Cascade pass rate per cohort
    ax = axes[1, 2]
    cohort_pass = (
        metrics_df.groupby("cohort")["pass_cascade"]
        .agg(["sum", "count"])
        .assign(pass_pct=lambda d: 100 * d["sum"] / d["count"])
    )
    bars = ax.bar(
        cohort_pass.index,
        cohort_pass["pass_pct"],
        color=[COHORT_COLORS.get(c, "gray") for c in cohort_pass.index],
    )
    ax.set_title("Cascade Pass Rate per Cohort")
    ax.set_ylabel("% pairs passing all checks")
    ax.set_ylim(0, 105)
    for bar, (_, row) in zip(bars, cohort_pass.iterrows()):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f"{row['pass_pct']:.0f}%\n(n={int(row['sum'])})",
                ha="center", va="bottom", fontsize=8)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Saved dashboard: %s", out_path)


# ===========================================================================
# Per-cohort processing
# ===========================================================================

def process_cohort(
    cohort: str,
    data_dir: Path,
    out_dir: Path,
    report_dir: Path,
    thresholds: dict,
    max_pairs: int | None,
    notes_suffix: str = "",
    max_acuity: int = 5,
) -> dict:
    logger.info("=== Cohort: %s ===", cohort)

    pairs  = load_notes(cohort, data_dir, max_pairs, notes_suffix)
    inputs = load_inputs(cohort, data_dir)

    if not pairs:
        return {"cohort": cohort, "error": "no notes found"}

    # Drop whole pairs whose true acuity is above the cap (e.g. ESI 4/5 with
    # max_acuity=3) so the test set matches the model's label space. Acuity is
    # shared across versions; read it from the original note record.
    if max_acuity < 5:
        before = len(pairs)
        pairs = {
            sid: v for sid, v in pairs.items()
            if (v["original"].get("acuity") is None)
            or (int(float(v["original"]["acuity"])) <= max_acuity)
        }
        dropped = before - len(pairs)
        if dropped:
            logger.info("  dropped %d pairs with acuity > %d", dropped, max_acuity)

    # Compute TF-IDF similarities for the whole batch at once
    logger.info("  Computing TF-IDF similarities (%d pairs)...", len(pairs))
    tfidf_sims = build_similarity_index(pairs)

    # Validate each pair
    all_metrics: list[dict] = []
    passing_records: list[dict] = []

    for sid, pair in pairs.items():
        m = validate_pair(sid, pair, inputs, tfidf_sims[sid], thresholds)
        all_metrics.append(m)

        if m["pass_cascade"]:
            inp = inputs.get(sid, {})
            passing_records.append(build_passing_record(sid, pair, inp, m))

    metrics_df = pd.DataFrame(all_metrics)

    # Save detailed metrics
    metrics_path = out_dir / f"validated_pairs_{cohort}{notes_suffix}.csv"
    metrics_df.to_csv(metrics_path, index=False)
    logger.info("  Saved metrics: %s", metrics_path)

    # Save passing pairs
    passing_path = out_dir / f"validated_pairs_{cohort}{notes_suffix}_passing.jsonl"
    with open(passing_path, "w") as f:
        for rec in passing_records:
            f.write(json.dumps(rec, default=str) + "\n")
    logger.info("  Saved passing pairs: %s  (%d / %d)",
                passing_path, len(passing_records), len(pairs))

    n_total = len(metrics_df)
    summary_row = {
        "cohort": cohort,
        "n_pairs_total": n_total,
        "n_pairs_pass": len(passing_records),
        "pass_rate_pct": round(100 * len(passing_records) / max(n_total, 1), 1),
        "pass_length_pct":   round(100 * metrics_df["pass_length"].mean(), 1),
        "pass_age_pct":      round(100 * metrics_df["pass_age"].mean(), 1),
        "pass_med_pct":      round(100 * metrics_df["pass_med"].mean(), 1),
        "pass_pmh_pct":      round(100 * metrics_df["pass_pmh"].mean(), 1),
        "pass_sim_pct":      round(100 * metrics_df["pass_sim"].mean(), 1),
        "median_med_jacc":   round(metrics_df["med_jaccard"].median(), 3),
        "median_pmh_jacc":   round(metrics_df["pmh_jaccard"].median(), 3),
        "median_tfidf_sim":  round(metrics_df["tfidf_sim"].median(), 3),
        "median_age_delta":  round(metrics_df["age_delta_extracted"].dropna().median(), 1)
            if metrics_df["age_delta_extracted"].dropna().shape[0] > 0 else None,
    }
    return summary_row, metrics_df


# ===========================================================================
# Main
# ===========================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Phase 4: Validate counterfactual triage note pairs."
    )
    parser.add_argument("--cohorts", nargs="+", default=["all"],
                        help="Cohorts to process (or 'all')")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=DATA_DIR,
                        help="Output directory for CSVs and passing JSONL")
    parser.add_argument("--report-dir", type=Path, default=REPORT_DIR)
    parser.add_argument("--max-pairs", type=int, default=None,
                        help="Max pairs per cohort (for testing)")
    parser.add_argument("--notes-suffix", default="",
                        help="Input note suffix: '' -> triage_notes_{cohort}.jsonl, "
                             "'_atomic' -> triage_notes_{cohort}_atomic.jsonl. "
                             "Also suffixes the output validated_pairs files.")
    parser.add_argument("--max-acuity", type=int, default=5, choices=[1, 2, 3, 4, 5],
                        help="Drop pairs with true acuity above this (default 5 = keep all; "
                             "use 3 to match a 3-class model)")
    # Threshold overrides
    parser.add_argument("--min-words",   type=int,   default=DEFAULT_MIN_WORDS)
    parser.add_argument("--age-cf-min",  type=int,   default=DEFAULT_AGE_CF_MIN)
    parser.add_argument("--min-med-jacc",type=float, default=DEFAULT_MED_JACCARD)
    parser.add_argument("--min-pmh-jacc",type=float, default=DEFAULT_PMH_JACCARD)
    parser.add_argument("--min-sim",     type=float, default=DEFAULT_MIN_SIM)
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)s  %(message)s",
        datefmt="%H:%M:%S",
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)

    thresholds = {
        "min_words":   args.min_words,
        "age_cf_min":  args.age_cf_min,
        "med_jaccard": args.min_med_jacc,
        "pmh_jaccard": args.min_pmh_jacc,
        "min_sim":     args.min_sim,
    }
    logger.info("Thresholds: %s", thresholds)

    cohorts = COHORTS if "all" in args.cohorts else args.cohorts

    all_summaries: list[dict] = []
    all_metrics_dfs: list[pd.DataFrame] = []

    for cohort in cohorts:
        result = process_cohort(
            cohort=cohort,
            data_dir=args.data_dir,
            out_dir=args.out_dir,
            report_dir=args.report_dir,
            thresholds=thresholds,
            max_pairs=args.max_pairs,
            notes_suffix=args.notes_suffix,
            max_acuity=args.max_acuity,
        )
        if isinstance(result, dict) and "error" in result:
            logger.error("  %s: %s", cohort, result["error"])
            all_summaries.append(result)
        else:
            summary_row, metrics_df = result
            all_summaries.append(summary_row)
            all_metrics_dfs.append(metrics_df)

    if not all_metrics_dfs:
        logger.error("No data processed. Check input files.")
        return

    all_metrics = pd.concat(all_metrics_dfs, ignore_index=True)
    summary_df  = pd.DataFrame([s for s in all_summaries if "error" not in s])

    # Save combined summary
    summary_path = args.report_dir / "phase4_validation_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    logger.info("Saved summary: %s", summary_path)

    # Generate dashboard
    try:
        plot_dashboard(all_metrics, summary_df, args.report_dir / "phase4_validation.png")
    except Exception as exc:
        logger.warning("Plotting failed: %s", exc)

    # Print summary table
    print("\n" + "=" * 70)
    print("PHASE 4 VALIDATION SUMMARY")
    print("=" * 70)
    print(f"{'Cohort':<12} {'Total':>7} {'Pass':>7} {'Rate':>7}  "
          f"{'Len':>5} {'Age':>5} {'Med':>5} {'PMH':>5} {'Sim':>5}")
    print("-" * 70)
    for row in all_summaries:
        if "error" in row:
            print(f"  {row['cohort']:<12}  ERROR — {row['error']}")
            continue
        print(
            f"  {row['cohort']:<12} {row['n_pairs_total']:>6} {row['n_pairs_pass']:>6} "
            f"{row['pass_rate_pct']:>6.1f}%  "
            f"{row['pass_length_pct']:>4.0f}% {row['pass_age_pct']:>4.0f}% "
            f"{row['pass_med_pct']:>4.0f}% {row['pass_pmh_pct']:>4.0f}% "
            f"{row['pass_sim_pct']:>4.0f}%"
        )

    total_pass  = sum(r.get("n_pairs_pass", 0) for r in all_summaries)
    total_pairs = sum(r.get("n_pairs_total", 0) for r in all_summaries)
    print("=" * 70)
    print(f"  TOTAL: {total_pass:,} / {total_pairs:,} pairs passing  "
          f"({100*total_pass/max(total_pairs,1):.1f}%)")
    print("\nMedians across all pairs:")
    print(f"  Med Jaccard : {all_metrics['med_jaccard'].median():.3f}")
    print(f"  PMH Jaccard : {all_metrics['pmh_jaccard'].median():.3f}")
    print(f"  TF-IDF sim  : {all_metrics['tfidf_sim'].median():.3f}")
    delta = all_metrics["age_delta_extracted"].dropna()
    print(f"  Age Δ (CF-orig extracted): median={delta.median():.1f}y, "
          f"mean={delta.mean():.1f}y")
    print("=" * 70)
    print("\nOutputs:")
    print(f"  Dashboard : {args.report_dir}/phase4_validation.png")
    print(f"  Summary   : {summary_path}")
    print(f"  Pairs     : {args.out_dir}/validated_pairs_{{cohort}}_passing.jsonl")


if __name__ == "__main__":
    main()
