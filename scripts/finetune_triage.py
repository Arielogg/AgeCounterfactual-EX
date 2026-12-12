#!/usr/bin/env python3
"""
Phase 5a: Fine-tune MedGemma 4b for ED triage acuity prediction.

Uses LoRA adapters on a 16-bit (bfloat16) base model for fine-tuning.
Model takes a triage note → predicts ESI acuity score (1–3 by default, see --max-acuity).

NOTE: default is --bits 16 (LoRA, no quantization). 4-bit QLoRA (--bits 4) is
supported but gives grad_norm=0 / no learning on this setup, so do not use it.

Training data: data/derived/train/triage_notes_train_atomic.jsonl
  Each record: {stay_id, acuity, version, triage_note, ...}

Usage:
    # Full run
    python scripts/finetune_triage.py \
        --train-data data/derived/train/triage_notes_train_atomic.jsonl \
        --out-dir models/triage_medgemma_atomic_3e \
        --epochs 3

    # Quick smoke test (100 samples, 1 epoch)
    python scripts/finetune_triage.py \
        --train-data data/derived/train/triage_notes_train_atomic.jsonl \
        --out-dir /tmp/triage_test \
        --max-samples 100 \
        --epochs 1
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


def setup_logging(out_dir: Path, rank: int = 0) -> None:
    """Configure logging to both stderr and a per-rank file."""
    out_dir.mkdir(parents=True, exist_ok=True)
    log_file = out_dir / f"train_rank{rank}.log"

    fmt = f"%(asctime)s [rank{rank}] %(levelname)s %(message)s"
    datefmt = "%H:%M:%S"

    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stderr)]
    handlers.append(logging.FileHandler(log_file, mode="a"))

    logging.basicConfig(level=logging.INFO, format=fmt, datefmt=datefmt, handlers=handlers, force=True)
    logger.info("Logging to %s", log_file)


def log_gpu_memory(tag: str = "") -> None:
    """Log current GPU memory usage for all visible devices."""
    try:
        import torch
        for i in range(torch.cuda.device_count()):
            alloc = torch.cuda.memory_allocated(i) / 1e9
            reserved = torch.cuda.memory_reserved(i) / 1e9
            total = torch.cuda.get_device_properties(i).total_memory / 1e9
            logger.info("GPU %d %s — allocated %.2f GB / reserved %.2f GB / total %.2f GB",
                        i, tag, alloc, reserved, total)
    except Exception as exc:
        logger.warning("Could not read GPU memory: %s", exc)

# ---------------------------------------------------------------------------
# ESI acuity descriptions (used in the prompt)
# ---------------------------------------------------------------------------
ESI_DESCRIPTIONS = {
    1: "Immediate — life-threatening, requires immediate intervention",
    2: "Emergent — high risk, should not wait",
    3: "Urgent — stable but needs multiple resources",
    4: "Less urgent — one resource expected",
    5: "Non-urgent — no resources expected",
}

SYSTEM_PROMPT = (
    "You are an emergency department triage expert. "
    "Given an ED triage note, predict the Emergency Severity Index (ESI) acuity score. "
    "ESI 1 = most urgent (immediate, life-threatening). "
    "ESI 3 = urgent (stable but needs multiple resources). "
    "Respond with ONLY a single digit: 1, 2, or 3."
)


# ---------------------------------------------------------------------------
# Data loading and formatting
# ---------------------------------------------------------------------------

def load_records(path: Path, max_samples: int | None, max_acuity: int = 5) -> list[dict]:
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            # Require valid acuity and non-empty note
            acuity = rec.get("acuity")
            note   = rec.get("triage_note", "")
            if acuity is None or not note or int(acuity) not in range(1, max_acuity + 1):
                continue
            records.append(rec)
            if max_samples and len(records) >= max_samples:
                break
    logger.info("Loaded %d records from %s (max_acuity=%d)", len(records), path, max_acuity)
    return records


def format_example(rec: dict, tokenizer) -> str:
    """Format one record as a chat-template string for SFT."""
    note   = rec["triage_note"].strip()
    acuity = str(int(rec["acuity"]))

    messages = [
        {"role": "user",   "content": f"{SYSTEM_PROMPT}\n\nTriage note:\n{note}"},
        {"role": "model",  "content": acuity},
    ]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )


# ---------------------------------------------------------------------------
# Weighted sampler for class imbalance
# ---------------------------------------------------------------------------

def make_weighted_sampler(dataset, acuity_col: str = "acuity"):
    """Return a WeightedRandomSampler that up-samples rare acuity classes."""
    from torch.utils.data import WeightedRandomSampler
    import torch

    counts = {}
    for ex in dataset:
        a = ex[acuity_col]
        counts[a] = counts.get(a, 0) + 1

    weight_per_class = {a: 1.0 / c for a, c in counts.items()}
    weights = [weight_per_class[ex[acuity_col]] for ex in dataset]
    return WeightedRandomSampler(
        weights=torch.tensor(weights, dtype=torch.float),
        num_samples=len(weights),
        replacement=True,
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune MedGemma 4b for triage acuity prediction")
    parser.add_argument("--model",       default="google/medgemma-1.5-4b-it")
    parser.add_argument("--train-data",  type=Path, default=Path("data/derived/train/triage_notes_train_atomic.jsonl"))
    parser.add_argument("--out-dir",     type=Path, default=Path("models/triage_medgemma_atomic_3e"))
    parser.add_argument("--epochs",      type=int,   default=3)
    parser.add_argument("--batch-size",  type=int,   default=16,   help="Per-device train batch size")
    parser.add_argument("--grad-accum",  type=int,   default=1,   help="Gradient accumulation steps")
    parser.add_argument("--lr",          type=float, default=2e-4)
    parser.add_argument("--max-seq-len", type=int,   default=1024)
    parser.add_argument("--lora-r",      type=int,   default=16)
    parser.add_argument("--lora-alpha",  type=int,   default=32)
    parser.add_argument("--lora-dropout",type=float, default=0.05)
    parser.add_argument("--bits",        type=int,   default=16, choices=[4, 8, 16],
                        help="Quantization bits (16=LoRA no quant, default; 4=QLoRA gives grad_norm=0, do not use)")
    parser.add_argument("--eval-frac",   type=float, default=0.05,
                        help="Fraction of data held out for validation")
    parser.add_argument("--max-samples", type=int,   default=None,
                        help="Cap total samples (for testing)")
    parser.add_argument("--max-acuity",  type=int,   default=3, choices=[1, 2, 3, 4, 5],
                        help="Drop records with acuity > this value (default: 3, drops ESI 4 and 5)")
    parser.add_argument("--weighted-sampling", action="store_true",
                        help="Up-sample rare acuity classes during training")
    parser.add_argument("--seed",        type=int,   default=42)
    parser.add_argument("--resume-from-checkpoint", type=str, default=None,
                        help="Path to a checkpoint dir to resume training from")
    args = parser.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", -1))
    world_size = int(os.environ.get("WORLD_SIZE", 1))

    setup_logging(args.out_dir, rank=max(local_rank, 0))
    logger.info("Command: %s", " ".join(sys.argv))
    logger.info("local_rank=%d  world_size=%d  bits=%d", local_rank, world_size, args.bits)

    # bitsandbytes quantization is incompatible with plain DDP (torchrun)
    if world_size > 1 and args.bits in (4, 8):
        logger.error(
            "QLoRA (%d-bit) + DDP (world_size=%d) is not supported by bitsandbytes. "
            "Either run on a single GPU (drop torchrun) or use --bits 16 for multi-GPU LoRA.",
            args.bits, world_size,
        )
        sys.exit(1)

    random.seed(args.seed)
    np.random.seed(args.seed)

    # ── Imports (heavy, defer until needed) ──────────────────────────────────
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoTokenizer,
        AutoModelForCausalLM,
        BitsAndBytesConfig,
    )
    from trl import SFTTrainer, SFTConfig

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # ── Load tokenizer ────────────────────────────────────────────────────────
    logger.info("Loading tokenizer: %s", args.model)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.model_max_length = args.max_seq_len

    # ── Load and format data ──────────────────────────────────────────────────
    records = load_records(args.train_data, args.max_samples, args.max_acuity)

    random.shuffle(records)
    n_eval  = max(1, int(len(records) * args.eval_frac))
    eval_recs  = records[:n_eval]
    train_recs = records[n_eval:]

    logger.info("Train: %d  Eval: %d", len(train_recs), len(eval_recs))

    # Acuity distribution
    from collections import Counter
    dist = Counter(int(r["acuity"]) for r in train_recs)
    logger.info("Train acuity distribution: %s", dict(sorted(dist.items())))

    def format_batch(batch):
        return {"text": [format_example(r, tokenizer) for r in batch]}

    _train_ds = Dataset.from_list(train_recs)
    train_dataset = _train_ds.map(
        lambda ex: {"text": format_example(ex, tokenizer)},
        remove_columns=_train_ds.column_names,
    )
    _eval_ds = Dataset.from_list(eval_recs)
    eval_dataset = _eval_ds.map(
        lambda ex: {"text": format_example(ex, tokenizer)},
        remove_columns=_eval_ds.column_names,
    )

    # ── Load model ────────────────────────────────────────────────────────────
    log_gpu_memory("before model load")
    logger.info("Loading model: %s (%d-bit)", args.model, args.bits)

    bnb_config = None
    if args.bits == 4:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    elif args.bits == 8:
        bnb_config = BitsAndBytesConfig(load_in_8bit=True)

    # For DDP (torchrun/accelerate), each rank owns one GPU; for single-process
    # or quantized loads, "auto" spreads across visible devices.
    device_map = {"": local_rank} if local_rank >= 0 else "auto"

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=bnb_config,
        device_map=device_map,
        torch_dtype=torch.bfloat16 if args.bits == 16 else None,
        trust_remote_code=True,
    )

    if args.bits in (4, 8):
        model = prepare_model_for_kbit_training(model)

    # ── LoRA config ───────────────────────────────────────────────────────────
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    # Required for gradient checkpointing + LoRA in DDP
    model.enable_input_require_grads()
    log_gpu_memory("after model + LoRA load")

    # ── Training args ─────────────────────────────────────────────────────────
    sft_config = SFTConfig(
        output_dir=str(args.out_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        bf16=True,
        logging_steps=50,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        dataset_text_field="text",
        seed=args.seed,
        report_to="none",
    )

    # ── Completion-only collator ──────────────────────────────────────────────
    # Loss is computed only on the model's response turn (the acuity digit),
    # not on the prompt. MedGemma uses Gemma chat format: <start_of_turn>model\n
    # Implemented inline for compatibility with older TRL versions.
    import torch as _torch

    _response_ids = tokenizer.encode("<start_of_turn>model\n", add_special_tokens=False)
    _pad_id = tokenizer.pad_token_id
    logger.info("Response template token IDs: %s → %s",
                "<start_of_turn>model\\n", _response_ids)
    logger.info("Response template decoded back: %r",
                tokenizer.decode(_response_ids))

    def _verify_template(dataset, n=3):
        """Check that the response template appears in the first n examples."""
        tpl = _response_ids
        for i, ex in enumerate(dataset):
            if i >= n:
                break
            # Dataset has "text" strings at this point; tokenize to get ids
            text = ex["text"] if "text" in ex else str(ex)
            ids = tokenizer.encode(text, add_special_tokens=False)
            found = any(
                ids[j: j + len(tpl)] == tpl
                for j in range(len(ids) - len(tpl) + 1)
            )
            logger.info(
                "Example %d: len=%d  template_found=%s  text_tail=%r",
                i, len(ids), found, text[-150:],
            )
            if not found:
                logger.error(
                    "Response template NOT FOUND in example %d — all labels will be -100 "
                    "(no gradient). Check chat template format.", i
                )

    class _CompletionOnlyCollator:
        """Mask all prompt tokens so loss is computed only on the completion."""

        def __init__(self):
            self._n_calls = 0
            self._n_template_miss = 0

        def __call__(self, features: list[dict]) -> dict:
            self._n_calls += 1
            # Ensure ids and attn are plain Python lists (handle tensor inputs)
            input_ids_list = [list(f["input_ids"]) for f in features]
            attention_list = [
                list(f["attention_mask"]) if "attention_mask" in f
                else [0 if x == _pad_id else 1 for x in input_ids_list[i]]
                for i, f in enumerate(features)
            ]
            max_len = max(len(x) for x in input_ids_list)

            padded_ids, padded_attn, padded_labels = [], [], []
            batch_template_miss = 0
            batch_active_tokens = 0

            for ids, attn in zip(input_ids_list, attention_list):
                pad_len = max_len - len(ids)
                ids  = ids  + [_pad_id] * pad_len
                attn = attn + [0]       * pad_len
                labels = list(ids)

                # Find last occurrence of the response template token sequence
                resp_start = -1
                tpl = _response_ids
                for i in range(len(ids) - len(tpl), -1, -1):
                    if ids[i: i + len(tpl)] == tpl:
                        resp_start = i + len(tpl)
                        break

                if resp_start == -1:
                    batch_template_miss += 1
                    self._n_template_miss += 1

                # Mask everything before (and including) the response template
                for j in range(resp_start if resp_start >= 0 else len(labels)):
                    labels[j] = -100
                # Also mask padding
                for j in range(len(labels)):
                    if attn[j] == 0:
                        labels[j] = -100

                batch_active_tokens += sum(1 for l in labels if l != -100)
                padded_ids.append(ids)
                padded_attn.append(attn)
                padded_labels.append(labels)

            # Log diagnostics every 50 batches
            if self._n_calls % 50 == 1:
                total = len(features)
                logger.info(
                    "[collator] batch=%d  template_miss=%d/%d  active_tokens=%d  "
                    "cumulative_misses=%d",
                    self._n_calls, batch_template_miss, total,
                    batch_active_tokens, self._n_template_miss,
                )
                if batch_active_tokens == 0:
                    logger.error(
                        "[collator] ALL labels are -100 in this batch — model receives "
                        "zero gradient. Training loss will not decrease."
                    )

            return {
                "input_ids":      _torch.tensor(padded_ids,    dtype=_torch.long),
                "attention_mask": _torch.tensor(padded_attn,   dtype=_torch.long),
                "labels":         _torch.tensor(padded_labels, dtype=_torch.long),
            }

    data_collator = _CompletionOnlyCollator()

    # Sanity-check template detection before training starts
    logger.info("Verifying response template detection on training examples...")
    _verify_template(train_dataset, n=3)

    # ── Gradient norm callback ────────────────────────────────────────────────
    from transformers import TrainerCallback

    class _GradNormCallback(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if not logs:
                return
            loss = logs.get("loss")
            if loss is None:
                return
            step = state.global_step
            logger.info("[step %d] loss=%.4f", step, loss)
            if step >= args.logging_steps and loss > 4.5:
                logger.warning(
                    "[step %d] loss=%.4f — still high after %d steps. "
                    "If loss is not decreasing, ensure --bits 16 (4-bit QLoRA gives grad_norm=0 here).",
                    step, loss, step,
                )

    # ── Trainer ───────────────────────────────────────────────────────────────
    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        data_collator=data_collator,
        callbacks=[_GradNormCallback()],
    )

    log_gpu_memory("before training")
    logger.info("Starting training...")
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    log_gpu_memory("after training")

    # ── Save ──────────────────────────────────────────────────────────────────
    logger.info("Saving model → %s", args.out_dir)
    trainer.save_model(str(args.out_dir))
    tokenizer.save_pretrained(str(args.out_dir))

    # Save training config for reproducibility
    config_path = args.out_dir / "finetune_config.json"
    with open(config_path, "w") as f:
        json.dump(vars(args), f, indent=2, default=str)
    logger.info("Config saved → %s", config_path)

    print(f"\nDone. Model saved to {args.out_dir}")
    print("To run inference: python scripts/predict_triage.py --model-dir", args.out_dir)


if __name__ == "__main__":
    main()
