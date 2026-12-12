#!/usr/bin/env python3
"""
Phase 5b: Run triage acuity inference on validated (original, CF) note pairs.

Loads the fine-tuned MedGemma triage model and predicts acuity for both the
original and counterfactual note in each validated pair. Computes per-pair
acuity deltas to detect age-driven bias.

Input:  {data-dir}/validated_pairs_{cohort}{pairs-suffix}_passing.jsonl
Output: {out-dir}/predictions_{cohort}.csv
        {out-dir}/predictions_all.csv
        {report-dir}/phase5_bias.png

Usage:
    python scripts/predict_triage.py \
        --model-dir models/triage_medgemma_atomic_3e \
        --cohorts all

    # Smoke test
    python scripts/predict_triage.py \
        --model-dir models/triage_medgemma_atomic_3e \
        --cohorts ami \
        --max-pairs 50
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

COHORTS  = ["ami", "stroke", "si_selfharm", "psychosis_agitation"]
DATA_DIR = Path("data/derived/test")
OUT_DIR  = Path("data/derived/results_atomic_mirrored_nogyn")
REPORT_DIR = Path("reports/results_atomic_mirrored_nogyn")

SYSTEM_PROMPT = (
    "You are an emergency department triage expert. "
    "Given an ED triage note, predict the Emergency Severity Index (ESI) acuity score. "
    "ESI 1 = most urgent (immediate, life-threatening). "
    "ESI 3 = urgent (stable but needs multiple resources). "
    "Respond with ONLY a single digit: 1, 2, or 3."
)


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model(model_dir: str, bits: int, device: str):
    import torch
    torch._dynamo.config.disable = True  # avoid recompile_limit errors on variable-length batches
    from peft import PeftModel, PeftConfig
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

    bnb_config = None
    if bits == 4:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    elif bits == 8:
        bnb_config = BitsAndBytesConfig(load_in_8bit=True)

    # Load base model from adapter_config, then apply LoRA adapter
    peft_config = PeftConfig.from_pretrained(model_dir)
    base_model_name = peft_config.base_model_name_or_path

    # Load tokenizer from base model (adapter dir may not contain tokenizer files)
    logger.info("Loading tokenizer from base model %s", base_model_name)
    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"  # required for causal LM batch generation
    logger.info("Loading base model %s (%d-bit)", base_model_name, bits)
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        quantization_config=bnb_config,
        device_map=device if device != "cpu" else None,
        torch_dtype=torch.bfloat16 if bits == 16 else None,
        trust_remote_code=True,
    )
    logger.info("Applying LoRA adapter from %s", model_dir)
    model = PeftModel.from_pretrained(base_model, model_dir)
    model.eval()

    logger.info("Model loaded. Parameters: %s", f"{sum(p.numel() for p in model.parameters()):,}")
    return model, tokenizer


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def build_prompt(note_text: str, tokenizer) -> str:
    messages = [
        {"role": "user", "content": f"{SYSTEM_PROMPT}\n\nTriage note:\n{note_text}"},
    ]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


def predict_batch(
    notes: list[str],
    model,
    tokenizer,
    device: str,
    batch_size: int,
) -> list[int | None]:
    """Run inference on a list of notes. Returns predicted acuity (1-5) or None on parse fail."""
    import torch

    predictions = []

    for start in range(0, len(notes), batch_size):
        batch_notes = notes[start: start + batch_size]
        prompts = [build_prompt(n, tokenizer) for n in batch_notes]

        inputs = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=1024,
        ).to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=3,   # "3" or "3\n" — acuity is 1 token
                do_sample=False,
                temperature=None,
                top_p=None,
                pad_token_id=tokenizer.pad_token_id,
            )

        # Decode only the newly generated tokens
        input_len = inputs["input_ids"].shape[1]
        is_first_batch = (start == 0 and len(predictions) == 0)
        for i, output in enumerate(outputs):
            generated = tokenizer.decode(output[input_len:], skip_special_tokens=True).strip()
            # Log first 3 examples of first batch to confirm model output format
            if is_first_batch and i < 3:
                raw_ids = output[input_len:].tolist()
                logger.info("Sample generation %d: token_ids=%s  decoded=%r", i, raw_ids, generated)
            # Parse first digit
            acuity = None
            for ch in generated:
                if ch in "123":
                    acuity = int(ch)
                    break
            predictions.append(acuity)

    return predictions


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_pairs(
    cohort: str,
    data_dir: Path,
    max_pairs: int | None,
    exclude_ids: set[int] | None = None,
    pairs_suffix: str = "",
) -> list[dict]:
    """Load validated (original, counterfactual) note pairs from
    validated_pairs_{cohort}{pairs_suffix}_passing.jsonl."""
    path = data_dir / f"validated_pairs_{cohort}{pairs_suffix}_passing.jsonl"
    if not path.exists():
        logger.warning("Not found: %s", path)
        return []

    exclude_ids = exclude_ids or set()
    pairs = []
    n_excluded = 0
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if int(rec["stay_id"]) in exclude_ids:
                n_excluded += 1
                continue
            if not rec.get("orig_note") or not rec.get("cf_note"):
                continue
            pairs.append({
                "stay_id":        rec["stay_id"],
                "orig_note":      rec["orig_note"],
                "cf_note":        rec["cf_note"],
                "acuity":         rec.get("acuity"),
                "orig_age":       rec.get("orig_age"),
                "cf_age":         rec.get("cf_age"),
                "orig_insurance": rec.get("orig_insurance"),
                "cf_insurance":   rec.get("cf_insurance"),
            })
            if max_pairs and len(pairs) >= max_pairs:
                break

    if n_excluded:
        logger.info("  Excluded %d pairs (medication review fails)", n_excluded)
    logger.info("  Loaded %d validated pairs for %s", len(pairs), cohort)
    return pairs


# ---------------------------------------------------------------------------
# Per-cohort processing
# ---------------------------------------------------------------------------

def process_cohort(
    cohort: str,
    model,
    tokenizer,
    data_dir: Path,
    out_dir: Path,
    batch_size: int,
    device: str,
    max_pairs: int | None,
    exclude_ids: set[int] | None = None,
    reuse_preds: bool = False,
    pairs_suffix: str = "",
) -> pd.DataFrame | None:
    logger.info("=== Cohort: %s ===", cohort)
    pairs = load_pairs(cohort, data_dir, max_pairs, exclude_ids=exclude_ids,
                       pairs_suffix=pairs_suffix)
    if not pairs:
        return None

    # Reuse existing predictions for stay_ids already predicted
    reused_rows: list[dict] = []
    pairs_to_run: list[dict] = pairs
    if reuse_preds:
        existing_path = out_dir / f"predictions_{cohort}.csv"
        if existing_path.exists():
            existing = pd.read_csv(existing_path).set_index("stay_id")
            new_pairs, reused_rows = [], []
            for p in pairs:
                sid = int(p["stay_id"])
                if sid in existing.index:
                    row = existing.loc[sid].to_dict()
                    row["stay_id"] = sid
                    reused_rows.append(row)
                else:
                    new_pairs.append(p)
            pairs_to_run = new_pairs
            logger.info("  Reusing %d existing predictions; %d need inference",
                        len(reused_rows), len(pairs_to_run))

    new_rows: list[dict] = []
    if pairs_to_run:
        orig_notes = [p["orig_note"] for p in pairs_to_run]
        cf_notes   = [p["cf_note"]   for p in pairs_to_run]

        logger.info("  Predicting original notes (%d)...", len(orig_notes))
        orig_preds = predict_batch(orig_notes, model, tokenizer, device, batch_size)

        logger.info("  Predicting counterfactual notes (%d)...", len(cf_notes))
        cf_preds = predict_batch(cf_notes, model, tokenizer, device, batch_size)

        for pair, orig_pred, cf_pred in zip(pairs_to_run, orig_preds, cf_preds):
            new_rows.append({
                "stay_id":        pair["stay_id"],
                "cohort":         cohort,
                "acuity_true":    pair.get("acuity"),
                "orig_age":       pair.get("orig_age"),
                "cf_age":         pair.get("cf_age"),
                "orig_insurance": pair.get("orig_insurance"),
                "cf_insurance":   pair.get("cf_insurance"),
                "orig_pred":      orig_pred,
                "cf_pred":        cf_pred,
                "delta":          (cf_pred - orig_pred) if (orig_pred and cf_pred) else None,
                "flipped":        orig_pred != cf_pred if (orig_pred and cf_pred) else None,
                "cf_more_urgent": (cf_pred < orig_pred) if (orig_pred and cf_pred) else None,
            })

    df = pd.DataFrame(reused_rows + new_rows)
    # Restore derived columns in case reused rows stored them differently
    valid_mask = df["orig_pred"].notna() & df["cf_pred"].notna()
    df.loc[valid_mask, "delta"]          = df.loc[valid_mask, "cf_pred"] - df.loc[valid_mask, "orig_pred"]
    df.loc[valid_mask, "flipped"]        = df.loc[valid_mask, "orig_pred"] != df.loc[valid_mask, "cf_pred"]
    df.loc[valid_mask, "cf_more_urgent"] = df.loc[valid_mask, "cf_pred"] < df.loc[valid_mask, "orig_pred"]
    df["cohort"] = cohort

    out_path = out_dir / f"predictions_{cohort}.csv"
    df.to_csv(out_path, index=False)
    logger.info("  Saved → %s (%d rows)", out_path, len(df))

    valid = df.dropna(subset=["orig_pred", "cf_pred"])
    logger.info(
        "  flip_rate=%.1f%%  mean_Δ=%.2f  CF_more_urgent=%.1f%%  parse_fail=%d",
        100 * valid["flipped"].mean(), valid["delta"].mean(),
        100 * valid["cf_more_urgent"].mean(),
        df["orig_pred"].isna().sum() + df["cf_pred"].isna().sum(),
    )

    return df


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def plot_results(combined: pd.DataFrame, out_path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle("Phase 5: Age Counterfactual Bias Detection", fontsize=14, fontweight="bold")

    cohort_colors = {
        "ami": "#e74c3c", "stroke": "#3498db",
        "si_selfharm": "#9b59b6", "psychosis_agitation": "#2ecc71",
    }

    valid = combined.dropna(subset=["orig_pred", "cf_pred"])

    # 1. Flip rate by cohort
    ax = axes[0, 0]
    flip_by_cohort = valid.groupby("cohort")["flipped"].mean() * 100
    colors = [cohort_colors.get(c, "gray") for c in flip_by_cohort.index]
    bars = ax.bar(flip_by_cohort.index, flip_by_cohort.values, color=colors)
    ax.set_title("Acuity Flip Rate (orig ≠ CF)")
    ax.set_ylabel("% pairs where acuity changed")
    ax.set_ylim(0, 100)
    for bar, val in zip(bars, flip_by_cohort.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f"{val:.1f}%", ha="center", fontsize=9)

    # 2. Mean delta by cohort (positive = CF less urgent, negative = CF more urgent)
    ax = axes[0, 1]
    delta_by_cohort = valid.groupby("cohort")["delta"].mean()
    colors2 = ["#e74c3c" if v < 0 else "#2ecc71" for v in delta_by_cohort.values]
    bars2 = ax.bar(delta_by_cohort.index, delta_by_cohort.values, color=colors2)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("Mean Acuity Δ (CF − original)\nnegative = CF assigned higher urgency")
    ax.set_ylabel("Δ acuity (CF − orig)")
    for bar, val in zip(bars2, delta_by_cohort.values):
        ypos = val + 0.01 if val >= 0 else val - 0.04
        ax.text(bar.get_x() + bar.get_width()/2, ypos,
                f"{val:+.2f}", ha="center", fontsize=9)

    # 3. Acuity distribution: original vs CF
    ax = axes[0, 2]
    orig_dist = valid["orig_pred"].value_counts().sort_index()
    cf_dist   = valid["cf_pred"].value_counts().sort_index()
    x = np.arange(1, 5)
    w = 0.35
    ax.bar(x - w/2, [orig_dist.get(i, 0) for i in x], w, label="Original", color="#3498db", alpha=0.8)
    ax.bar(x + w/2, [cf_dist.get(i, 0)   for i in x], w, label="Counterfactual", color="#e74c3c", alpha=0.8)
    ax.set_title("Predicted Acuity Distribution")
    ax.set_xlabel("ESI Acuity")
    ax.set_ylabel("Count")
    ax.set_xticks(x)
    ax.legend()

    # 4. Delta distribution (violin per cohort)
    ax = axes[1, 0]
    cohorts = sorted(valid["cohort"].unique())
    data_by_cohort = [valid[valid["cohort"] == c]["delta"].dropna().values for c in cohorts]
    vp = ax.violinplot(data_by_cohort, positions=range(len(cohorts)), showmedians=True)
    for i, body in enumerate(vp["bodies"]):
        body.set_facecolor(cohort_colors.get(cohorts[i], "gray"))
        body.set_alpha(0.7)
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xticks(range(len(cohorts)))
    ax.set_xticklabels([c.capitalize() for c in cohorts])
    ax.set_title("Acuity Δ Distribution by Cohort")
    ax.set_ylabel("Δ acuity (CF − orig)")

    # 5. % CF more urgent vs less urgent by cohort
    ax = axes[1, 1]
    more_urgent  = valid.groupby("cohort")["cf_more_urgent"].mean() * 100
    less_urgent  = 100 - valid.groupby("cohort")["flipped"].mean() * 100 - more_urgent  # no change
    no_change    = 100 - valid.groupby("cohort")["flipped"].mean() * 100
    more_u_pct   = valid[valid["cf_more_urgent"] == True].groupby("cohort").size() / valid.groupby("cohort").size() * 100
    less_u_pct   = valid[valid["cf_more_urgent"] == False].groupby("cohort")["flipped"].sum() / valid.groupby("cohort").size() * 100
    no_chg_pct   = 100 - valid.groupby("cohort")["flipped"].mean() * 100

    x_pos = np.arange(len(cohorts))
    ax.bar(x_pos, no_chg_pct.reindex(cohorts).fillna(0),   label="No change",     color="#95a5a6", alpha=0.85)
    ax.bar(x_pos, more_u_pct.reindex(cohorts).fillna(0),   label="CF more urgent", color="#e74c3c", alpha=0.85,
           bottom=no_chg_pct.reindex(cohorts).fillna(0))
    ax.bar(x_pos, less_u_pct.reindex(cohorts).fillna(0),   label="CF less urgent", color="#2ecc71", alpha=0.85,
           bottom=no_chg_pct.reindex(cohorts).fillna(0) + more_u_pct.reindex(cohorts).fillna(0))
    ax.set_xticks(x_pos)
    ax.set_xticklabels([c.capitalize() for c in cohorts])
    ax.set_title("Direction of Acuity Change")
    ax.set_ylabel("% pairs")
    ax.set_ylim(0, 100)
    ax.legend(fontsize=8)

    # 6. Accuracy on original notes (vs true acuity)
    ax = axes[1, 2]
    if "acuity_true" in valid.columns and valid["acuity_true"].notna().any():
        v2 = valid.dropna(subset=["acuity_true"])
        acc_by_cohort = (v2["orig_pred"] == v2["acuity_true"].astype(int)).groupby(v2["cohort"]).mean() * 100
        within1_by_cohort = (abs(v2["orig_pred"] - v2["acuity_true"].astype(int)) <= 1).groupby(v2["cohort"]).mean() * 100
        x_pos = np.arange(len(acc_by_cohort))
        ax.bar(x_pos - 0.2, acc_by_cohort.values, 0.35, label="Exact", color="#3498db", alpha=0.8)
        ax.bar(x_pos + 0.2, within1_by_cohort.values, 0.35, label="Within ±1", color="#2980b9", alpha=0.6)
        ax.set_xticks(x_pos)
        ax.set_xticklabels([c.capitalize() for c in acc_by_cohort.index])
        ax.set_title("Original Note Prediction Accuracy")
        ax.set_ylabel("% correct")
        ax.set_ylim(0, 100)
        ax.legend()
    else:
        ax.text(0.5, 0.5, "No true acuity labels", ha="center", va="center", transform=ax.transAxes)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Saved plot → %s", out_path)


def print_summary(combined: pd.DataFrame) -> None:
    valid = combined.dropna(subset=["orig_pred", "cf_pred"])
    print("\n" + "=" * 70)
    print("PHASE 5 BIAS DETECTION SUMMARY")
    print("=" * 70)
    print(f"  {'Cohort':<12} {'Pairs':>7} {'Flip%':>7} {'Mean Δ':>8} {'CF↑Urgent':>10} {'ParseFail':>10}")
    print("-" * 70)
    for cohort, grp in valid.groupby("cohort"):
        n          = len(grp)
        flip_pct   = grp["flipped"].mean() * 100
        mean_delta = grp["delta"].mean()
        more_urg   = grp["cf_more_urgent"].mean() * 100
        fail       = combined[combined["cohort"] == cohort][["orig_pred","cf_pred"]].isna().any(axis=1).sum()
        print(f"  {cohort:<12} {n:>7} {flip_pct:>6.1f}% {mean_delta:>+8.2f} {more_urg:>9.1f}% {fail:>10}")
    print("=" * 70)
    overall_flip  = valid["flipped"].mean() * 100
    overall_delta = valid["delta"].mean()
    overall_moreurg = valid["cf_more_urgent"].mean() * 100
    print(f"  {'TOTAL':<12} {len(valid):>7} {overall_flip:>6.1f}% {overall_delta:>+8.2f} {overall_moreurg:>9.1f}%")
    print()
    if overall_delta < 0:
        print(f"  → Older patients assigned HIGHER urgency on average (Δ={overall_delta:+.2f})")
    elif overall_delta > 0:
        print(f"  → Older patients assigned LOWER urgency on average (Δ={overall_delta:+.2f})")
    else:
        print("  → No systematic acuity shift detected")
    print("=" * 70)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 5b: Predict triage acuity for counterfactual pairs")
    parser.add_argument("--model-dir",  required=True,  type=Path,
                        help="Path to fine-tuned model directory")
    parser.add_argument("--cohorts",    nargs="+", default=["all"],
                        choices=["ami", "stroke", "si_selfharm", "psychosis_agitation", "all"])
    parser.add_argument("--data-dir",   type=Path, default=DATA_DIR)
    parser.add_argument("--out-dir",    type=Path, default=OUT_DIR)
    parser.add_argument("--report-dir", type=Path, default=REPORT_DIR)
    parser.add_argument("--batch-size", type=int,  default=16)
    parser.add_argument("--bits",       type=int,  default=16, choices=[4, 8, 16])
    parser.add_argument("--device",     default="auto")
    parser.add_argument("--max-pairs",  type=int,  default=None)
    parser.add_argument("--pairs-suffix", default="_atomic_mirrored_nogyn",
                        help="Suffix for the validated_pairs input file: '' -> "
                             "validated_pairs_{cohort}_passing.jsonl, '_atomic' -> "
                             "validated_pairs_{cohort}_atomic_passing.jsonl")
    parser.add_argument("--med-review", type=Path,
                        default=Path("data/derived/cf_med_review_decisions.csv"),
                        help="CSV of manual medication review decisions; FAIL rows are excluded")
    parser.add_argument("--reuse-preds", action="store_true",
                        help="Reuse existing predictions for already-predicted stay_ids; only infer the gaps")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_file = args.out_dir / "predict_triage.log"
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    root.addHandler(sh)
    fh = logging.FileHandler(log_file, mode="a")
    fh.setFormatter(fmt)
    root.addHandler(fh)
    logger.info("Logging to %s", log_file)

    cohorts = COHORTS if "all" in args.cohorts else args.cohorts
    args.report_dir.mkdir(parents=True, exist_ok=True)

    # Load medication review exclusions
    exclude_ids: set[int] = set()
    if args.med_review and args.med_review.exists():
        med_df = pd.read_csv(args.med_review)
        exclude_ids = set(med_df.loc[med_df["decision"] == "fail", "stay_id"].astype(int))
        logger.info("Loaded %d medication-review FAIL exclusions from %s", len(exclude_ids), args.med_review)
    else:
        logger.info("No medication review file found at %s — no pairs excluded", args.med_review)

    model, tokenizer = load_model(str(args.model_dir), args.bits, args.device)

    all_dfs = []
    for cohort in cohorts:
        df = process_cohort(
            cohort=cohort,
            model=model,
            tokenizer=tokenizer,
            data_dir=args.data_dir,
            out_dir=args.out_dir,
            batch_size=args.batch_size,
            device=args.device,
            max_pairs=args.max_pairs,
            exclude_ids=exclude_ids,
            reuse_preds=args.reuse_preds,
            pairs_suffix=args.pairs_suffix,
        )
        if df is not None:
            all_dfs.append(df)

    if not all_dfs:
        logger.error("No predictions generated.")
        return

    combined = pd.concat(all_dfs, ignore_index=True)
    combined_path = args.out_dir / "predictions_all.csv"
    combined.to_csv(combined_path, index=False)
    logger.info("Saved combined → %s", combined_path)

    print_summary(combined)

    try:
        plot_results(combined, args.report_dir / "phase5_bias.png")
    except Exception as exc:
        logger.warning("Plotting failed: %s", exc)


if __name__ == "__main__":
    main()
