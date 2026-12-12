#!/usr/bin/env python3
"""
Train TabCF VAE on ED triage data.

Hyperparameters match the original TABCF paper:
  D_TOKEN=4, N_HEAD=1, FACTOR=32, NUM_LAYERS=2
  gumbel_softmax=True (L1 cat loss during training)
  Adaptive beta: starts at max_beta=1e-2, decays by lambd=0.7 on patience=10
  1500 epochs, batch_size=4096

After training, saves:
  models/tabcf_age_cat/encoder.pt   — Encoder_model weights
  models/tabcf_age_cat/decoder.pt   — Decoder_model weights
  models/tabcf_age_cat/train_z.npy  — latent embeddings for training set
  models/tabcf_age_cat/val_z.npy    — latent embeddings for val set

Usage:
    python -m tabcf.train_vae --data-dir data/tabcf_age_cat --out-dir models/tabcf_age_cat
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torch.optim.lr_scheduler import ReduceLROnPlateau

from tabcf.vae.model import Model_VAE, Encoder_model, Decoder_model

# ── Original TABCF hyperparameters ───────────────────────────────────────────
D_TOKEN = 4
N_HEAD = 1
FACTOR = 32
NUM_LAYERS = 2
LR = 1e-3
WD = 0
BATCH_SIZE = 4096
NUM_EPOCHS = 1500
MAX_BETA = 1e-2
MIN_BETA = 1e-5
LAMBD = 0.7   # beta decay factor
PATIENCE = 10  # epochs without improvement before decaying beta


def load_data(data_dir: str) -> dict:
    data = {}
    with open(os.path.join(data_dir, "info.json")) as f:
        data["info"] = json.load(f)
    for split in ["train", "val"]:
        data[f"X_num_{split}"] = np.load(os.path.join(data_dir, f"X_num_{split}.npy"))
        data[f"X_cat_{split}"] = np.load(os.path.join(data_dir, f"X_cat_{split}.npy"))
        data[f"y_{split}"] = np.load(os.path.join(data_dir, f"y_{split}.npy"))
    return data


def compute_loss(
    X_num: torch.Tensor,
    X_cat: torch.Tensor,
    Recon_X_num: torch.Tensor,
    Recon_X_cat: list[torch.Tensor],
    mu_z: torch.Tensor,
    logvar_z: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Returns (num_loss, cat_loss, kl_loss, acc).

    Cat loss uses L1 (Gumbel-softmax outputs vs one-hot targets).
    This matches the original TABCF training when gumbel_softmax=True.
    """
    if X_num.shape[-1] == 0:
        num_loss = torch.tensor(0.0, device=device)
    else:
        num_loss = (X_num - Recon_X_num).pow(2).mean()

    cat_loss_fn = nn.L1Loss()
    cat_loss = torch.tensor(0.0, device=device)
    acc = torch.tensor(0.0, device=device)
    total_num = 0

    for idx, x_cat in enumerate(Recon_X_cat):
        if x_cat is not None:
            x_cat_ohe = F.one_hot(X_cat[:, idx], num_classes=x_cat.shape[-1]).float()
            cat_loss = cat_loss + cat_loss_fn(x_cat, x_cat_ohe)
            acc = acc + (x_cat.argmax(dim=-1) == X_cat[:, idx]).float().sum()
            total_num += X_cat.shape[0]

    if len(Recon_X_cat) > 0:
        cat_loss = cat_loss / len(Recon_X_cat)
    if total_num > 0:
        acc = acc / total_num

    # KL divergence
    temp = 1 + logvar_z - mu_z.pow(2) - logvar_z.exp()
    kl_loss = -0.5 * torch.mean(temp.mean(-1).mean())

    return num_loss, cat_loss, kl_loss, acc


def main():
    parser = argparse.ArgumentParser(description="Train TabCF VAE")
    parser.add_argument("--data-dir", default="data/tabcf_age_cat")
    parser.add_argument("--out-dir", default="models/tabcf_age_cat")
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--max-beta", type=float, default=MAX_BETA)
    parser.add_argument("--min-beta", type=float, default=MIN_BETA)
    parser.add_argument("--lambd", type=float, default=LAMBD)
    parser.add_argument("--d-token", type=int, default=D_TOKEN)
    parser.add_argument("--n-layers", type=int, default=NUM_LAYERS)
    parser.add_argument("--n-heads", type=int, default=N_HEAD)
    parser.add_argument("--factor", type=int, default=FACTOR)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)

    # ── Load data ──────────────────────────────────────────────────────────
    print(f"Loading data from {args.data_dir}...")
    data = load_data(args.data_dir)
    info = data["info"]

    d_numerical = info["d_numerical"]
    categories = info["categories"]

    X_num_train = torch.tensor(data["X_num_train"], dtype=torch.float32)
    X_cat_train = torch.tensor(data["X_cat_train"], dtype=torch.long)
    X_num_val = torch.tensor(data["X_num_val"], dtype=torch.float32)
    X_cat_val = torch.tensor(data["X_cat_val"], dtype=torch.long)

    print(f"  Train: {len(X_num_train):,}  Val: {len(X_num_val):,}")
    print(f"  Numerical: {d_numerical}  Categorical: {categories}")

    # ── DataLoader ──────────────────────────────────────────────────────────
    train_dataset = TensorDataset(X_num_train, X_cat_train)
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=4
    )

    X_num_val_dev = X_num_val.to(device)
    X_cat_val_dev = X_cat_val.to(device)

    # ── Model ───────────────────────────────────────────────────────────────
    model = Model_VAE(
        num_layers=args.n_layers,
        d_numerical=d_numerical,
        categories=categories,
        d_token=args.d_token,
        n_head=args.n_heads,
        factor=args.factor,
        bias=True,
        gumbel_softmax=True,   # L1 loss mode during training
        tau=1.0,
        sigmoid=False,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nModel parameters: {n_params:,}")
    print(f"Device: {device}")

    # ── Optimizer + scheduler ────────────────────────────────────────────────
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=WD)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.95, patience=10)

    # ── Adaptive beta ────────────────────────────────────────────────────────
    beta = args.max_beta
    best_val_loss = float("inf")
    patience_counter = 0

    print(f"\nTraining for {args.epochs} epochs  (beta={beta:.4f}, batch_size={args.batch_size})...")
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):

        # ── Training ──────────────────────────────────────────────────────
        model.train()
        curr_num = curr_cat = curr_kl = 0.0
        curr_count = 0

        for x_num, x_cat in train_loader:
            x_num = x_num.to(device)
            x_cat = x_cat.to(device)

            optimizer.zero_grad()
            Recon_X_num, Recon_X_cat, mu_z, std_z = model(x_num, x_cat)
            loss_num, loss_cat, loss_kl, _ = compute_loss(
                x_num, x_cat, Recon_X_num, Recon_X_cat, mu_z, std_z, device
            )
            loss = loss_num + loss_cat + beta * loss_kl
            loss.backward()
            optimizer.step()

            bs = x_num.shape[0]
            curr_num += loss_num.item() * bs
            curr_cat += loss_cat.item() * bs
            curr_kl += loss_kl.item() * bs
            curr_count += bs

        train_num = curr_num / curr_count
        train_cat = curr_cat / curr_count
        train_kl = curr_kl / curr_count

        # ── Validation ──────────────────────────────────────────────────────
        model.eval()
        with torch.no_grad():
            Recon_X_num_v, Recon_X_cat_v, mu_z_v, std_z_v = model(X_num_val_dev, X_cat_val_dev)
            val_num, val_cat, val_kl, val_acc = compute_loss(
                X_num_val_dev, X_cat_val_dev,
                Recon_X_num_v, Recon_X_cat_v,
                mu_z_v, std_z_v, device,
            )

        # Model selection on cat loss only (val_mse * 0 + val_ce, as in TABCF)
        val_loss = val_cat.item()
        scheduler.step(val_loss)

        # ── Beta adaptive decay ─────────────────────────────────────────────
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), os.path.join(args.out_dir, "model.pt"))
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                patience_counter = 0
                if beta > args.min_beta:
                    beta = max(beta * args.lambd, args.min_beta)

        if epoch % 50 == 0 or epoch == 1:
            elapsed = (time.time() - start_time) / 60
            print(
                f"epoch {epoch:4d}: beta={beta:.5f}  "
                f"train(num={train_num:.4f} cat={train_cat:.4f} kl={train_kl:.4f})  "
                f"val(num={val_num:.4f} cat={val_cat:.4f} acc={val_acc:.3f})  "
                f"[{elapsed:.1f}m]"
            )

    # ── Post-training: save encoder + decoder + z embeddings ────────────────
    print("\nSaving encoder, decoder, and latent embeddings...")
    model.load_state_dict(torch.load(os.path.join(args.out_dir, "model.pt"), map_location=device))
    model.eval()

    pre_encoder = Encoder_model(
        num_layers=args.n_layers,
        d_numerical=d_numerical,
        categories=categories,
        d_token=args.d_token,
        n_head=args.n_heads,
        factor=args.factor,
    ).to(device)

    pre_decoder = Decoder_model(
        num_layers=args.n_layers,
        d_numerical=d_numerical,
        categories=categories,
        d_token=args.d_token,
        n_head=args.n_heads,
        factor=args.factor,
        gumbel_softmax=True,
        tau=1.0,
        sigmoid=False,
    ).to(device)

    with torch.no_grad():
        pre_encoder.load_weights(model)
        pre_decoder.load_weights(model)

        torch.save(pre_encoder.state_dict(), os.path.join(args.out_dir, "encoder.pt"))
        torch.save(pre_decoder.state_dict(), os.path.join(args.out_dir, "decoder.pt"))
        print("  Saved encoder.pt and decoder.pt")

        # Latent embeddings (strip CLS → [n, n_tokens, d_token])
        X_num_train_dev = X_num_train.to(device)
        X_cat_train_dev = X_cat_train.to(device)

        # Process in batches to avoid OOM
        batch_size = 4096
        train_z_list = []
        for i in range(0, len(X_num_train_dev), batch_size):
            z_batch = pre_encoder(X_num_train_dev[i:i+batch_size], X_cat_train_dev[i:i+batch_size])
            train_z_list.append(z_batch[:, 1:, :].cpu().numpy())   # strip CLS
        train_z = np.concatenate(train_z_list, axis=0)

        val_z_list = []
        for i in range(0, len(X_num_val_dev), batch_size):
            z_batch = pre_encoder(X_num_val_dev[i:i+batch_size], X_cat_val_dev[i:i+batch_size])
            val_z_list.append(z_batch[:, 1:, :].cpu().numpy())
        val_z = np.concatenate(val_z_list, axis=0)

        np.save(os.path.join(args.out_dir, "train_z.npy"), train_z)
        np.save(os.path.join(args.out_dir, "val_z.npy"), val_z)
        print(f"  Saved train_z.npy {train_z.shape} and val_z.npy {val_z.shape}")

    total_time = (time.time() - start_time) / 60
    print(f"\nTraining complete in {total_time:.1f} min")
    print(f"Best val cat loss: {best_val_loss:.4f}")
    print(f"Output: {args.out_dir}")


if __name__ == "__main__":
    main()
