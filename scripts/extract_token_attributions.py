#!/usr/bin/env python3
"""
Phase 6a: Extract token-level gradient×input attributions and mean-pooled
hidden states from the fine-tuned triage model.

For each (orig, CF) note in the predictions dataset, computes:
  - Gradient × input attribution score per token  ||∂L/∂e_i ⊙ e_i||₂
  - Mean-pooled final-layer hidden state for the note

The gradient is taken w.r.t. the logit of the model's own predicted class
(Phase 5 prediction), so attributions explain *what drove that specific prediction*.

Loads the model in bfloat16 (no quantization) to allow gradient flow.

Input:
    {pred-dir}/predictions_{cohort}.csv    (Phase 5b output)
    {data-dir}/validated_pairs_{cohort}{pairs-suffix}_passing.jsonl  (Phase 4 output)
    {model-dir}/  (fine-tuned model / LoRA adapter)

Output:
    {out-dir}/attributions_{cohort}.h5
        Groups: "{stay_id}/orig", "{stay_id}/cf"
        Datasets: "attributions" (seq_len,), "hidden_mean" (hidden_dim,)
        Attrs: stay_id, version, flipped, orig_pred, cf_pred, n_tokens
    {out-dir}/tokens_{cohort}.jsonl
        {"stay_id": int, "version": str, "tokens": [str, ...]}

Usage:
    python scripts/extract_token_attributions.py --cohorts all
    python scripts/extract_token_attributions.py --cohorts ami --flipped-only
    python scripts/extract_token_attributions.py --cohorts ami --max-pairs 50
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

COHORTS = ["ami", "stroke", "si_selfharm", "psychosis_agitation"]
MAX_SEQ_LEN = 1024  # truncate notes to this many tokens; matches the context
                    # used at prediction (predict_triage.py) and fine-tuning
                    # (finetune_triage.py). Was 512, which truncated ~25% of
                    # notes shorter than the model actually saw when predicting.

SYSTEM_PROMPT = (
    "You are an emergency department triage expert. "
    "Given an ED triage note, predict the Emergency Severity Index (ESI) acuity score. "
    "ESI 1 = most urgent (immediate, life-threatening). "
    "ESI 3 = urgent (stable but needs multiple resources). "
    "Respond with ONLY a single digit: 1, 2, or 3."
)


# ---------------------------------------------------------------------------
# Model loading (bfloat16, no quantization — needed for gradient computation)
# ---------------------------------------------------------------------------

def load_model_for_attribution(model_dir: str, device: str):
    """Load fine-tuned model in bfloat16 with gradient-enabled inference."""
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM

    logger.info("Loading tokenizer from %s", model_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_path = Path(model_dir)
    has_adapter = (model_path / "adapter_config.json").exists()

    if has_adapter:
        # LoRA adapter: load base model then apply + merge adapter
        import json as _json
        adapter_cfg = _json.loads((model_path / "adapter_config.json").read_text())
        base_model_id = adapter_cfg.get("base_model_name_or_path", model_dir)
        logger.info("Detected LoRA adapter. Base model: %s", base_model_id)
        logger.info("Loading base model in bfloat16...")
        from peft import PeftModel
        base = AutoModelForCausalLM.from_pretrained(
            base_model_id,
            torch_dtype=torch.bfloat16,
            device_map=device if device != "cpu" else None,
            trust_remote_code=True,
        )
        model = PeftModel.from_pretrained(base, model_dir)
        logger.info("Merging LoRA weights for clean inference...")
        model = model.merge_and_unload()
    else:
        logger.info("Loading merged model in bfloat16 from %s", model_dir)
        model = AutoModelForCausalLM.from_pretrained(
            model_dir,
            torch_dtype=torch.bfloat16,
            device_map=device if device != "cpu" else None,
            trust_remote_code=True,
        )

    model.eval()
    logger.info("Model loaded: %s parameters", f"{sum(p.numel() for p in model.parameters()):,}")
    return model, tokenizer


# ---------------------------------------------------------------------------
# Attribution computation
# ---------------------------------------------------------------------------

def build_prompt(note: str, tokenizer) -> str:
    messages = [{"role": "user", "content": f"{SYSTEM_PROMPT}\n\nTriage note:\n{note}"}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def compute_attribution(
    model,
    tokenizer,
    note: str,
    pred_acuity: int,
    device: str,
    max_seq_len: int,
):
    """
    Compute gradient×input token attribution for a single note.

    Returns:
        attributions: np.ndarray (seq_len,) — L2 norm of grad × embedding per token
        hidden_mean:  np.ndarray (hidden_dim,) — mean-pooled final hidden state
        tokens:       list[str] — decoded token strings
    """
    import torch

    prompt = build_prompt(note, tokenizer)
    enc = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=max_seq_len,
    )
    input_ids = enc["input_ids"].to(device)
    attn_mask = enc.get("attention_mask", None)
    if attn_mask is not None:
        attn_mask = attn_mask.to(device)

    # Get input embeddings with gradient tracking
    embed_layer = model.get_input_embeddings()
    with torch.no_grad():
        embeds = embed_layer(input_ids)  # (1, seq_len, hidden_dim)
    embeds = embeds.detach().requires_grad_(True)

    # Forward pass using embeddings (so gradient flows to embeddings)
    outputs = model(
        inputs_embeds=embeds,
        attention_mask=attn_mask,
        output_hidden_states=True,
    )

    # Target logit: model's predicted class at the last output position
    target_token_id = tokenizer.encode(str(pred_acuity), add_special_tokens=False)
    if not target_token_id:
        raise ValueError(f"Cannot encode acuity {pred_acuity}")
    target_id = target_token_id[0]

    target_logit = outputs.logits[0, -1, target_id]

    # Backward pass
    model.zero_grad()
    if embeds.grad is not None:
        embeds.grad.zero_()
    target_logit.backward()

    # Attribution = ||gradient × embedding||₂ per token
    grad = embeds.grad  # (1, seq_len, hidden_dim)
    attr = (grad * embeds).norm(dim=-1).squeeze(0)  # (seq_len,)
    attr = attr.detach().float().cpu().numpy()

    # Mean-pooled final hidden state (use attention mask if available)
    last_hidden = outputs.hidden_states[-1].squeeze(0)  # (seq_len, hidden_dim)
    if attn_mask is not None:
        mask = attn_mask.squeeze(0).unsqueeze(-1).float().to(last_hidden.device)
        hidden_mean = (last_hidden * mask).sum(0) / mask.sum()
    else:
        hidden_mean = last_hidden.mean(0)
    hidden_mean = hidden_mean.detach().float().cpu().numpy()

    tokens = tokenizer.convert_ids_to_tokens(input_ids.squeeze(0).tolist())

    return attr, hidden_mean, tokens


# ---------------------------------------------------------------------------
# Per-cohort processing
# ---------------------------------------------------------------------------

_VITALS = ["temperature", "heartrate", "resprate", "o2sat", "sbp", "dbp"]


def complete_stay_ids(args) -> set[int]:
    """stay_ids whose source MIMIC triage has all 6 vitals present.

    Prefers a precomputed --complete-stays list (portable across machines);
    falls back to deriving it from the raw triage table.
    """
    if getattr(args, "complete_stays", None):
        ids = pd.read_csv(args.complete_stays)["stay_id"].astype(int)
        return set(ids)
    tri = pd.read_csv(args.triage, usecols=["stay_id"] + _VITALS)
    complete = ~tri[_VITALS].isna().any(axis=1)
    return set(tri.loc[complete, "stay_id"].astype(int))


def process_cohort(cohort: str, model, tokenizer, args, device: str):
    from tqdm import tqdm

    pred_dir = Path(args.pred_dir) if args.pred_dir else Path(args.data_dir)
    pred_path = pred_dir / f"predictions_{cohort}.csv"
    pairs_path = Path(args.data_dir) / f"validated_pairs_{cohort}{args.pairs_suffix}_passing.jsonl"

    if not pred_path.exists():
        logger.warning("Predictions not found: %s — skipping %s", pred_path, cohort)
        return
    if not pairs_path.exists():
        logger.warning("Pairs not found: %s — skipping %s", pairs_path, cohort)
        return

    preds = pd.read_csv(pred_path).dropna(subset=["orig_pred", "cf_pred"])
    preds["orig_pred"] = preds["orig_pred"].astype(int)
    preds["cf_pred"] = preds["cf_pred"].astype(int)
    preds["flipped"] = preds["orig_pred"] != preds["cf_pred"]

    if args.complete_only:
        keep = complete_stay_ids(args)
        before = len(preds)
        preds = preds[preds["stay_id"].isin(keep)]
        logger.info("Cohort %s: vitals-complete filter %d -> %d pairs",
                    cohort, before, len(preds))

    if args.flipped_only:
        preds = preds[preds["flipped"]]
        logger.info("Cohort %s: processing %d flipped pairs", cohort, len(preds))
    else:
        logger.info("Cohort %s: processing %d pairs total", cohort, len(preds))

    if args.max_pairs:
        preds = preds.head(args.max_pairs)

    # Load note text indexed by stay_id
    stay_to_notes: dict[int, tuple[str, str]] = {}
    with open(pairs_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            stay_to_notes[int(rec["stay_id"])] = (rec["orig_note"], rec["cf_note"])

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    h5_path = out_dir / f"attributions_{cohort}.h5"
    tok_path = out_dir / f"tokens_{cohort}.jsonl"

    n_ok = 0
    n_err = 0
    tok_records = []

    with h5py.File(h5_path, "w") as hf:
        for _, row in tqdm(preds.iterrows(), total=len(preds), desc=f"  {cohort}"):
            stay_id = int(row["stay_id"])
            if stay_id not in stay_to_notes:
                continue
            orig_note, cf_note = stay_to_notes[stay_id]

            for version, note, pred_acuity in [
                ("orig", orig_note, int(row["orig_pred"])),
                ("cf",   cf_note,  int(row["cf_pred"])),
            ]:
                try:
                    attr, hidden_mean, tokens = compute_attribution(
                        model, tokenizer, note, pred_acuity, device, args.max_seq_len
                    )
                except Exception as e:
                    logger.debug("Error %d/%s: %s", stay_id, version, e)
                    n_err += 1
                    continue

                key = f"{stay_id}/{version}"
                grp = hf.require_group(key)
                grp.create_dataset("attributions", data=attr.astype(np.float16))
                grp.create_dataset("hidden_mean",  data=hidden_mean.astype(np.float16))
                grp.attrs["cohort"]    = cohort
                grp.attrs["stay_id"]   = stay_id
                grp.attrs["version"]   = version
                grp.attrs["flipped"]   = bool(row["flipped"])
                grp.attrs["orig_pred"] = int(row["orig_pred"])
                grp.attrs["cf_pred"]   = int(row["cf_pred"])
                grp.attrs["n_tokens"]  = len(tokens)

                tok_records.append({
                    "stay_id": stay_id,
                    "version": version,
                    "tokens":  tokens,
                })
                n_ok += 1

    with open(tok_path, "w") as f:
        for rec in tok_records:
            f.write(json.dumps(rec) + "\n")

    logger.info(
        "Cohort %s: saved %d note attributions, %d errors → %s",
        cohort, n_ok, n_err, h5_path,
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Phase 6a: Extract gradient attributions")
    ap.add_argument("--model-dir",    default="models/triage_medgemma_atomic_3e")
    ap.add_argument("--cohorts",      nargs="+", default=["all"])
    ap.add_argument("--data-dir",     default="data/derived/test",
                    help="Directory containing validated_pairs_{cohort}{suffix}_passing.jsonl")
    ap.add_argument("--pred-dir",     default="data/derived/results_atomic_mirrored_nogyn",
                    help="Directory containing predictions_{cohort}.csv "
                         "(defaults to --data-dir if unset)")
    ap.add_argument("--pairs-suffix", default="_atomic_mirrored_nogyn",
                    help="Suffix on the validated_pairs filename: '' -> "
                         "validated_pairs_{cohort}_passing.jsonl, '_atomic' -> "
                         "validated_pairs_{cohort}_atomic_passing.jsonl")
    ap.add_argument("--out-dir",      default="data/derived/phase6_atomic_mirrored_nogyn")
    ap.add_argument("--device",       default=None,
                    help="cuda / cpu (default: cuda if available)")
    ap.add_argument("--flipped-only", action="store_true",
                    help="Only extract attributions for prediction-flipped pairs")
    ap.add_argument("--complete-only", action="store_true",
                    help="Only extract pairs whose source triage has all 6 vitals present")
    ap.add_argument("--triage", default="data/mimic-iv-ed-2.2/ed/triage.csv.gz",
                    help="Raw MIMIC triage table (for --complete-only)")
    ap.add_argument("--complete-stays", default=None,
                    help="CSV with a 'stay_id' column listing vitals-complete stays "
                         "(portable alternative to --triage for --complete-only)")
    ap.add_argument("--max-seq-len",  type=int, default=MAX_SEQ_LEN)
    ap.add_argument("--max-pairs",    type=int, default=None,
                    help="Limit pairs per cohort (for debugging)")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    import torch
    if args.device is None:
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("Using device: %s", args.device)

    cohorts = COHORTS if "all" in args.cohorts else args.cohorts

    model, tokenizer = load_model_for_attribution(args.model_dir, args.device)

    for cohort in cohorts:
        logger.info("=== Processing cohort: %s ===", cohort)
        process_cohort(cohort, model, tokenizer, args, args.device)

    logger.info("Done. Outputs in %s", args.out_dir)


if __name__ == "__main__":
    main()
