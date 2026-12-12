#!/usr/bin/env python3
"""
Generate age counterfactuals using the TabCF pipeline.

Pipeline:
  1. Load encoder.pt + decoder.pt (from train_vae.py)
  2. Load black_box_mlp.pkl (from train_black_box.py)
  3. For each YOUNG patient in the holdout cohort:
       a. Encode to latent z via pre_encoder (strip CLS → [n_tokens, d_token])
       b. Flatten: z_flat = z.reshape(-1)  → [z_flat_dim]
       c. Optimise z_flat via gradient descent:
            validity_loss    = -log P(old | Decoder_BlackBox(z_flat))
            proximity_loss   = ||z_flat - z_orig||^2
            plausibility_loss = ||z_flat - z_old_mean_train||^2
            total = validity + λ_prox * proximity + λ_plaus * plausibility
          immutable dims (gender, race tokens) are zeroed out in the gradient
          at each step.
       d. Decode optimised z → (x_hat_num, x_hat_cat)
       e. Inverse MinMax transform x_hat_num → raw numerical values
       f. Argmax x_hat_cat → category names
  4. Save paired (original, CF) CSV per cohort to data/derived/

Usage:
    python -m tabcf.generate_tabcf --cohort all
    python -m tabcf.generate_tabcf --cohort ami --max-iter 500
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from tabcf.vae.model import Encoder_model, Decoder_model, BBMLPCLF


# ── Constants ─────────────────────────────────────────────────────────────────

COHORTS = ["ami", "stroke", "si_selfharm", "psychosis_agitation"]


# ── Model loading ─────────────────────────────────────────────────────────────

def load_encoder(model_dir: str, info: dict, device: torch.device) -> Encoder_model:
    enc = Encoder_model(
        num_layers=2,
        d_numerical=info["d_numerical"],
        categories=info["categories"],
        d_token=info["token_dim"],
        n_head=1,
        factor=32,
    ).to(device)
    enc.load_state_dict(torch.load(os.path.join(model_dir, "encoder.pt"), map_location=device))
    enc.eval()
    return enc


def load_decoder(model_dir: str, info: dict, device: torch.device) -> Decoder_model:
    dec = Decoder_model(
        num_layers=2,
        d_numerical=info["d_numerical"],
        categories=info["categories"],
        d_token=info["token_dim"],
        n_head=1,
        factor=32,
        gumbel_softmax=True,
        tau=0.5,   # low tau → near-hard during optimisation
        sigmoid=False,
    ).to(device)
    dec.load_state_dict(torch.load(os.path.join(model_dir, "decoder.pt"), map_location=device))
    dec.eval()
    return dec


def load_black_box(data_dir: str, info: dict, device: torch.device) -> BBMLPCLF:
    clf = BBMLPCLF(info["ohe_input_dim"]).to(device)
    clf.load_state_dict(
        torch.load(os.path.join(data_dir, "black_box_mlp.pkl"), map_location=device)
    )
    clf.eval()
    for p in clf.parameters():
        p.requires_grad = False
    return clf


# ── Decoder + Black Box combined ──────────────────────────────────────────────

class DecoderBlackBox(nn.Module):
    """Differentiable: z_flat → decode → concatenate → black_box → P(old)."""

    def __init__(self, decoder: Decoder_model, black_box: BBMLPCLF,
                 n_tokens: int, token_dim: int):
        super().__init__()
        self.decoder = decoder
        self.black_box = black_box
        self.n_tokens = n_tokens
        self.token_dim = token_dim

    def forward(self, z_flat: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z_flat: [batch, n_tokens * token_dim]  (CLS already stripped)
        Returns:
            logits: [batch, 2]
        """
        z = z_flat.reshape(z_flat.shape[0], self.n_tokens, self.token_dim)
        x_hat_num, x_hat_cat = self.decoder(z)
        # Clamp numericals to [0, 1] (MinMax range) so the black box sees
        # valid-range inputs and gradients don't reward out-of-bound values.
        x_hat_num = torch.clamp(x_hat_num, 0.0, 1.0)
        # Concatenate: [minmax_num | OHE_cat]
        decoded = torch.cat([x_hat_num] + x_hat_cat, dim=-1)
        return self.black_box(decoded)


# ── Inverse transform ─────────────────────────────────────────────────────────

def inverse_minmax(X_num: np.ndarray, info: dict) -> np.ndarray:
    """Undo MinMax scaling: x_raw = x_scaled * data_range + data_min."""
    data_min = np.array(info["num_scaler_min"])
    data_range = np.array(info["num_scaler_scale"])
    return X_num * data_range + data_min


# ── Encode batch ─────────────────────────────────────────────────────────────

@torch.no_grad()
def encode_batch(
    encoder: Encoder_model,
    X_num: np.ndarray,
    X_cat: np.ndarray,
    device: torch.device,
    batch_size: int = 1024,
) -> np.ndarray:
    """Encode to latent z (CLS stripped, flattened)."""
    z_list = []
    n = len(X_num)
    for i in range(0, n, batch_size):
        x_num = torch.tensor(X_num[i:i+batch_size], dtype=torch.float32).to(device)
        x_cat = torch.tensor(X_cat[i:i+batch_size], dtype=torch.long).to(device)
        z = encoder(x_num, x_cat)[:, 1:, :]   # strip CLS: [b, n_tokens, d_token]
        z_list.append(z.cpu().numpy())
    return np.concatenate(z_list, axis=0)   # [n, n_tokens, d_token]


# ── Optimise z for one batch ──────────────────────────────────────────────────

def optimise_z_batch(
    z_orig_flat: torch.Tensor,
    db_model: DecoderBlackBox,
    z_plaus_target: torch.Tensor,
    immutable_z_dims: list[int],
    lambda_prox: float,
    lambda_plaus: float,
    max_iter: int,
    lr: float,
    device: torch.device,
    lambda_range: float = 0.0,
    flip_threshold: float = 0.95,
    range_margin: float = 0.05,
) -> torch.Tensor:
    """
    Optimise z_flat for a batch of samples.

    Args:
        z_orig_flat:      [batch, z_flat_dim]  — original young patient encodings
        db_model:         DecoderBlackBox
        z_plaus_target:   [batch, z_flat_dim]  — per-patient plausibility target
        immutable_z_dims: list of z indices to keep frozen (gender, race, pain_score)
        lambda_prox:      proximity loss weight (stay close to original z)
        lambda_plaus:     plausibility loss weight (pull toward z_old_mean target)
        max_iter:         max gradient-descent steps
        lr:               Adam learning rate
        device:           torch device
        lambda_range:     weight for range penalty — penalises decoded numerical
                          values outside [range_margin, 1-range_margin] in MinMax
                          space.  Prevents floor/ceiling saturation (e.g. HR→20).
                          Set to 0.0 to disable (default).
        flip_threshold:   P(old) threshold for per-sample early stopping.
                          Once a sample exceeds this probability it is frozen —
                          no further gradient updates are applied to it.
        range_margin:     MinMax-space margin for range penalty (default 0.05).

    Returns:
        z_opt_flat: [batch, z_flat_dim]  — optimised latent vectors
    """
    z_orig   = z_orig_flat.clone().detach().to(device)
    z_target = z_plaus_target.to(device)
    batch    = z_orig.shape[0]

    z = z_orig.clone().requires_grad_(True)
    optimizer = torch.optim.Adam([z], lr=lr)

    immutable_mask = torch.ones(z.shape[-1], dtype=torch.bool, device=device)
    if immutable_z_dims:
        immutable_mask[immutable_z_dims] = False   # False = immutable, will be frozen

    # Per-sample early stopping: track which samples still need optimisation
    active = torch.ones(batch, dtype=torch.bool, device=device)
    # Save best z for each sample the moment it first crosses flip_threshold
    z_best = z_orig.clone()

    for _ in range(max_iter):
        if not active.any():
            break

        optimizer.zero_grad()

        # Restore immutable dims to original values
        with torch.no_grad():
            z[:, ~immutable_mask] = z_orig[:, ~immutable_mask]

        # ── Forward: call decoder and black box separately so we can access
        #    unclamped numerical outputs for the range penalty ──────────────
        z_reshaped = z.reshape(batch, db_model.n_tokens, db_model.token_dim)
        x_hat_num_raw, x_hat_cat = db_model.decoder(z_reshaped)
        x_hat_num = torch.clamp(x_hat_num_raw, 0.0, 1.0)
        decoded   = torch.cat([x_hat_num] + x_hat_cat, dim=-1)
        logits    = db_model.black_box(decoded)
        probs     = F.softmax(logits, dim=-1)

        # ── Update active mask before computing loss ──────────────────────
        with torch.no_grad():
            newly_done = active & (probs[:, 1] > flip_threshold)
            z_best[newly_done] = z[newly_done].detach()
            active = active & ~newly_done

        # ── Losses computed only over still-active samples ────────────────
        idx = active.nonzero(as_tuple=True)[0]

        validity    = -torch.log(probs[idx, 1] + 1e-8).mean()
        proximity   = ((z[idx] - z_orig[idx]) ** 2).mean()
        plausibility = ((z[idx] - z_target[idx]) ** 2).mean()

        loss = validity + lambda_prox * proximity + lambda_plaus * plausibility

        if lambda_range > 0.0:
            # Penalise decoded numerical outputs that approach 0 or 1 in MinMax
            # space — these correspond to physiologically implausible extremes.
            range_penalty = (
                F.relu(x_hat_num_raw[idx] - (1.0 - range_margin))
                + F.relu(range_margin - x_hat_num_raw[idx])
            ).mean()
            loss = loss + lambda_range * range_penalty

        loss.backward()

        # Zero out gradients for immutable dims and already-converged samples
        with torch.no_grad():
            if z.grad is not None:
                z.grad[:, ~immutable_mask] = 0.0
                z.grad[~active] = 0.0

        optimizer.step()

    # Final: restore immutable dims; fill in best z for any sample that never
    # crossed the threshold (use their final optimised z)
    with torch.no_grad():
        z_best[active] = z[active].detach()
        z_best[:, ~immutable_mask] = z_orig[:, ~immutable_mask]

    return z_best.detach()


# ── Decode z → raw features ───────────────────────────────────────────────────

@torch.no_grad()
def decode_z_to_features(
    z_flat: torch.Tensor,
    decoder: Decoder_model,
    info: dict,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """
    Decode optimised z (CLS stripped, flat) to raw feature values.

    Returns:
        orig_num_raw: [n, d_numerical]  inverse-transformed numerical values
        cat_indices:  list of [n] arrays, one per categorical column
    """
    n_tokens = info["n_tokens"]
    token_dim = info["token_dim"]
    z = z_flat.reshape(z_flat.shape[0], n_tokens, token_dim)

    # Use argmax (deterministic) for final decoding — no Gumbel noise
    # We temporarily switch tau to near-0 behaviour via argmax on logits
    x_hat_num, x_hat_cat = decoder(z)

    x_num_np = x_hat_num.clamp(0.0, 1.0).cpu().numpy()
    x_num_raw = inverse_minmax(x_num_np, info)

    cat_indices = [logits.argmax(dim=-1).cpu().numpy() for logits in x_hat_cat]

    return x_num_raw, cat_indices


# ── Build output dataframe ────────────────────────────────────────────────────

def build_cf_dataframe(
    original_df: pd.DataFrame,
    orig_num_raw: np.ndarray,
    cf_num_raw: np.ndarray,
    orig_cat_idx: list[np.ndarray],
    cf_cat_idx: list[np.ndarray],
    info: dict,
) -> pd.DataFrame:
    """
    Build paired original + CF dataframe.

    Note: orig_num_raw is the VAE RECONSTRUCTION of the original (which differs
    slightly from the actual input due to VAE imperfection). We keep both.
    The actual original values are taken from original_df directly.
    """
    records = []
    cat_cols = info["cat_cols"]
    num_cols = info["num_cols"]
    category_names = info["category_names"]

    for i in range(len(original_df)):
        row = original_df.iloc[i]
        record: dict = {
            "stay_id": row.get("stay_id", np.nan),
            "subject_id": row.get("subject_id", np.nan),
            "age_original": row.get("age", np.nan),
            "age_group_original": row.get("age_group", "young"),
            "age_group_cf": "old",   # always flipping young → old
            "acuity": row.get("acuity", np.nan),
        }

        # Numerical: actual original from DataFrame, CF from decoder
        for j, col in enumerate(num_cols):
            # Actual original value from DataFrame (not VAE reconstruction)
            record[f"{col}_original"] = row.get(col, np.nan)
            record[f"{col}_cf"] = float(cf_num_raw[i, j])
            record[f"{col}_delta"] = float(cf_num_raw[i, j]) - float(row.get(col, np.nan))

        # Categorical
        for j, col in enumerate(cat_cols):
            names = category_names[col]
            orig_name = names[orig_cat_idx[j][i]]
            cf_name = names[cf_cat_idx[j][i]]
            record[f"{col}_original"] = orig_name
            record[f"{col}_cf"] = cf_name
            record[f"{col}_changed"] = orig_name != cf_name

        records.append(record)

    return pd.DataFrame(records)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="TabCF age counterfactual generation")
    parser.add_argument("--model-dir", default="models/tabcf_age_cat")
    parser.add_argument("--data-dir", default="data/tabcf_age_cat")
    parser.add_argument("--out-dir", default="data/derived/test")
    parser.add_argument("--cohort", default="all",
                        choices=["ami", "stroke", "si_selfharm", "psychosis_agitation", "all"])
    parser.add_argument("--max-iter", type=int, default=500,
                        help="Gradient-descent steps per sample batch")
    parser.add_argument("--lr", type=float, default=0.01,
                        help="Learning rate for z optimisation")
    parser.add_argument("--lambda-prox", type=float, default=0.5,
                        help="Proximity loss weight")
    parser.add_argument("--lambda-plaus", type=float, default=16.0,
                        help="Plausibility loss weight (pull toward z_old_mean)")
    parser.add_argument("--lambda-range", type=float, default=0.0,
                        help="Range penalty weight — penalises decoded vitals near MinMax "
                             "floor/ceiling; 0 = disabled.")
    parser.add_argument("--flip-threshold", type=float, default=0.95,
                        help="Per-sample early stopping: freeze a sample once P(old) "
                             "exceeds this threshold (default 0.95).")
    parser.add_argument("--patient-specific-target", action="store_true",
                        help="Use per-patient plausibility target: z_old_mean + (z_orig - z_young_mean). "
                             "Preserves individual variance while shifting to old distribution.")
    parser.add_argument("--batch-size", type=int, default=128,
                        help="Batch size for optimisation")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)

    # ── Load info.json ──────────────────────────────────────────────────────
    with open(os.path.join(args.data_dir, "info.json")) as f:
        info = json.load(f)

    immutable_z_dims: list[int] = info["immutable_z_dims"]
    n_tokens: int = info["n_tokens"]
    token_dim: int = info["token_dim"]
    z_flat_dim: int = info["z_flat_dim"]

    print(f"Info: n_tokens={n_tokens}, token_dim={token_dim}, z_flat_dim={z_flat_dim}")
    print(f"Immutable z dims: {immutable_z_dims}")

    # ── Load models ─────────────────────────────────────────────────────────
    print(f"\nLoading models from {args.model_dir}...")
    encoder = load_encoder(args.model_dir, info, device)
    decoder = load_decoder(args.model_dir, info, device)
    black_box = load_black_box(args.data_dir, info, device)

    db_model = DecoderBlackBox(decoder, black_box, n_tokens, token_dim).to(device)
    db_model.eval()

    # ── Compute mean z of OLD training patients (plausibility target) ──────
    print("\nComputing latent means from training set...")
    train_z = np.load(os.path.join(args.model_dir, "train_z.npy"))   # [n, n_tokens, d_token]
    y_train = np.load(os.path.join(args.data_dir, "y_train.npy"))    # binary: 1=old

    if len(train_z) != len(y_train):
        print(
            f"  train_z ({len(train_z):,}) / y_train ({len(y_train):,}) mismatch — "
            "re-encoding training data with current encoder..."
        )
        X_num_tr = np.load(os.path.join(args.data_dir, "X_num_train.npy"))
        X_cat_tr = np.load(os.path.join(args.data_dir, "X_cat_train.npy"))
        train_z = encode_batch(encoder, X_num_tr, X_cat_tr, device)
        np.save(os.path.join(args.model_dir, "train_z.npy"), train_z)
        print(f"  Re-encoded and saved train_z.npy ({len(train_z):,} rows)")

    train_z_flat = train_z.reshape(len(train_z), -1)                 # [n, z_flat_dim]
    old_mask   = y_train == 1
    young_mask = y_train == 0
    z_old_mean_flat = torch.tensor(
        train_z_flat[old_mask].mean(axis=0), dtype=torch.float32
    )
    z_young_mean_flat = torch.tensor(
        train_z_flat[young_mask].mean(axis=0), dtype=torch.float32
    )
    print(f"  Old training patients: {old_mask.sum():,}  Young: {young_mask.sum():,}")
    if args.patient_specific_target:
        print("  Plausibility target: PATIENT-SPECIFIC  (z_old_mean + (z_orig - z_young_mean))")
    else:
        print("  Plausibility target: GLOBAL  (z_old_mean)")

    # ── Process cohorts ──────────────────────────────────────────────────────
    cohorts = COHORTS if args.cohort == "all" else [args.cohort]

    for cohort_name in cohorts:
        holdout_dir = os.path.join(args.data_dir, f"holdout_{cohort_name}")
        if not os.path.exists(holdout_dir):
            print(f"\nSkipping {cohort_name}: holdout dir not found")
            continue

        print(f"\n{'='*60}")
        print(f"Processing cohort: {cohort_name}")
        print(f"{'='*60}")

        # Load holdout data
        X_num = np.load(os.path.join(holdout_dir, "X_num.npy"))   # MinMax-scaled
        X_cat = np.load(os.path.join(holdout_dir, "X_cat.npy"))   # label-encoded
        df = pd.read_csv(os.path.join(holdout_dir, "data.csv"))

        print(f"  Holdout: {len(df):,} patients")
        if "age_group" in df.columns:
            young_n = (df["age_group"] == "young").sum()
            print(f"  Young: {young_n:,}  (all are young for counterfactual generation)")

        # ── Encode original samples ─────────────────────────────────────────
        print("  Encoding to latent space...")
        z_orig = encode_batch(encoder, X_num, X_cat, device)      # [n, n_tokens, d_token]
        z_orig_flat = z_orig.reshape(len(z_orig), -1)             # [n, z_flat_dim]

        # ── Encode & decode originals for comparison ─────────────────────────
        print("  Reconstructing originals (for record)...")
        orig_num_raw_list = []
        orig_cat_idx_list = [[] for _ in info["cat_cols"]]

        with torch.no_grad():
            for i in range(0, len(z_orig_flat), 512):
                z_batch = torch.tensor(z_orig_flat[i:i+512], dtype=torch.float32).to(device)
                xn, xc = decoder(z_batch.reshape(-1, n_tokens, token_dim))
                orig_num_raw_list.append(inverse_minmax(xn.clamp(0.0, 1.0).cpu().numpy(), info))
                for j, logits in enumerate(xc):
                    orig_cat_idx_list[j].extend(logits.argmax(dim=-1).cpu().numpy().tolist())

        orig_num_raw = np.concatenate(orig_num_raw_list, axis=0)
        orig_cat_idx = [np.array(lst) for lst in orig_cat_idx_list]

        # ── Optimise z (in batches) ──────────────────────────────────────────
        print(f"  Optimising z ({args.max_iter} steps, lr={args.lr})...")
        z_opt_flat_list = []
        n = len(z_orig_flat)

        for start in range(0, n, args.batch_size):
            end = min(start + args.batch_size, n)
            z_batch = torch.tensor(z_orig_flat[start:end], dtype=torch.float32)

            if args.patient_specific_target:
                # Per-patient target: translate each patient from young-mean to old-mean
                # z_target_i = z_old_mean + (z_orig_i - z_young_mean)
                # Preserves individual variation while shifting the distribution to old space.
                z_plaus_target = (
                    z_old_mean_flat.unsqueeze(0)
                    + z_batch
                    - z_young_mean_flat.unsqueeze(0)
                )
            else:
                # Global target: all patients pulled toward the same z_old_mean
                z_plaus_target = z_old_mean_flat.unsqueeze(0).expand(len(z_batch), -1)

            z_opt_batch = optimise_z_batch(
                z_orig_flat=z_batch,
                db_model=db_model,
                z_plaus_target=z_plaus_target,
                immutable_z_dims=immutable_z_dims,
                lambda_prox=args.lambda_prox,
                lambda_plaus=args.lambda_plaus,
                max_iter=args.max_iter,
                lr=args.lr,
                device=device,
                lambda_range=args.lambda_range,
                flip_threshold=args.flip_threshold,
            )
            z_opt_flat_list.append(z_opt_batch.cpu())

            if (start // args.batch_size) % 5 == 0:
                # Check how many are classified as old
                with torch.no_grad():
                    logits = db_model(z_opt_batch.to(device))
                    probs = F.softmax(logits, dim=-1)
                    flip_rate = (probs[:, 1] > 0.5).float().mean().item()
                print(f"    Batch {start//args.batch_size}: flip_rate={flip_rate:.3f}  "
                      f"({start}/{n})")

        z_opt_flat = torch.cat(z_opt_flat_list, dim=0)   # [n, z_flat_dim]

        # ── Decode optimised z ───────────────────────────────────────────────
        print("  Decoding optimised z...")
        cf_num_raw_list = []
        cf_cat_idx_list = [[] for _ in info["cat_cols"]]

        with torch.no_grad():
            for i in range(0, len(z_opt_flat), 512):
                z_batch = z_opt_flat[i:i+512].to(device)
                # Use argmax for final decode (deterministic, not Gumbel)
                z_reshaped = z_batch.reshape(-1, n_tokens, token_dim)
                h = decoder.VAE_Decoder(z_reshaped)
                x_hat_num_raw = decoder.Detokenizer.weight.unsqueeze(0) * h[:, :info["d_numerical"]]
                x_hat_num = (x_hat_num_raw).sum(-1).clamp(0.0, 1.0)   # dot product, clamped to MinMax range
                cf_num_raw_list.append(inverse_minmax(x_hat_num.cpu().numpy(), info))
                for j, recon in enumerate(decoder.Detokenizer.cat_recons):
                    logits = recon(h[:, info["d_numerical"] + j])
                    cf_cat_idx_list[j].extend(logits.argmax(dim=-1).cpu().numpy().tolist())

        cf_num_raw = np.concatenate(cf_num_raw_list, axis=0)
        cf_cat_idx = [np.array(lst) for lst in cf_cat_idx_list]

        # ── Final flip rate ───────────────────────────────────────────────────
        with torch.no_grad():
            all_logits = []
            for i in range(0, len(z_opt_flat), 512):
                z_b = z_opt_flat[i:i+512].to(device)
                all_logits.append(db_model(z_b))
            all_logits = torch.cat(all_logits, dim=0)
            all_probs = F.softmax(all_logits, dim=-1)
            flip_rate = (all_probs[:, 1] > 0.5).float().mean().item()
            mean_p_old = all_probs[:, 1].mean().item()
        print(f"\n  Flip rate (P(old)>0.5): {flip_rate:.3f}  mean P(old): {mean_p_old:.3f}")

        # ── Build output dataframe ────────────────────────────────────────────
        cf_df = build_cf_dataframe(
            original_df=df,
            orig_num_raw=orig_num_raw,
            cf_num_raw=cf_num_raw,
            orig_cat_idx=orig_cat_idx,
            cf_cat_idx=cf_cat_idx,
            info=info,
        )

        # Attach black-box flip probability for downstream filtering
        cf_df.insert(cf_df.columns.get_loc("acuity") + 1,
                     "p_old_cf", all_probs[:, 1].cpu().numpy())

        # Keep only samples where the classifier flipped (P(old) > 0.5)
        cf_df_all = cf_df.copy()
        cf_df = cf_df[cf_df["p_old_cf"] > 0.5].reset_index(drop=True)
        print(f"\n  Flipped samples kept: {len(cf_df):,} / {len(cf_df_all):,} "
              f"({len(cf_df)/len(cf_df_all):.1%})")

        # Drop rows with physiologically implausible HR (< 40 bpm = severe bradycardia,
        # a MinMax floor saturation artefact from over-optimisation)
        hr_floor_mask = cf_df["heartrate_cf"] < 40
        n_hr_dropped = hr_floor_mask.sum()
        if n_hr_dropped > 0:
            cf_df = cf_df[~hr_floor_mask].reset_index(drop=True)
            print(f"  HR floor artefacts dropped (HR_cf < 40): {n_hr_dropped} "
                  f"({n_hr_dropped / (len(cf_df) + n_hr_dropped):.1%})")

        # Print vital deltas (flipped samples only)
        print("\n  Mean vital deltas (young → old CF, flipped only):")
        for col in info["num_cols"]:
            delta_col = f"{col}_delta"
            if delta_col in cf_df.columns:
                print(f"    Δ{col}: {cf_df[delta_col].mean():+.2f}")

        # Insurance shift
        ins_col = "insurance_cf"
        if ins_col in cf_df.columns:
            medicare_rate = (cf_df[ins_col] == "Medicare").mean()
            print(f"  Medicare rate in CFs: {medicare_rate:.3f}")

        # ── Save ──────────────────────────────────────────────────────────────
        out_path = os.path.join(args.out_dir, f"counterfactuals_tabcf_{cohort_name}.csv")
        cf_df.to_csv(out_path, index=False)
        print(f"\n  Saved → {out_path}  ({len(cf_df):,} rows, flipped only)")

    print("\nDone!")


if __name__ == "__main__":
    main()
