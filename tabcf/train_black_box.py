#!/usr/bin/env python3
"""
Train the black-box MLP classifier on OHE + MinMax-scaled features.

The classifier learns to distinguish young (0) vs old (1) patients from
their vitals and demographics (excluding age_group itself, which is the target).
This classifier is then used by generate_tabcf.py as the differentiable
signal for DiCE latent-space optimisation.

Input files (from prepare_tabcf_categorical_age.py):
  data/tabcf_age_cat/X_ohe_train.npy   — [minmax_num | OHE_cat], float32
  data/tabcf_age_cat/y_train.npy       — binary: 1=old, 0=young

Output:
  data/tabcf_age_cat/black_box_mlp.pkl — torch state dict

Usage:
    python -m tabcf.train_black_box --data-dir data/tabcf_age_cat
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.metrics import accuracy_score
from sklearn.utils import class_weight

from tabcf.vae.model import BBMLPCLF


def main():
    parser = argparse.ArgumentParser(description="Train black-box MLP classifier")
    parser.add_argument("--data-dir", default="data/tabcf_age_cat")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)

    # ── Load data ──────────────────────────────────────────────────────────
    print(f"Loading OHE data from {args.data_dir}...")
    X_ohe_train = np.load(os.path.join(args.data_dir, "X_ohe_train.npy"))
    y_train = np.load(os.path.join(args.data_dir, "y_train.npy"))

    X_ohe_val = np.load(os.path.join(args.data_dir, "X_ohe_val.npy"))
    y_val = np.load(os.path.join(args.data_dir, "y_val.npy"))

    with open(os.path.join(args.data_dir, "info.json")) as f:
        info = json.load(f)

    input_dim = X_ohe_train.shape[1]
    print(f"  Train: {len(X_ohe_train):,}  Val: {len(X_ohe_val):,}")
    print(f"  OHE input dim: {input_dim}")
    print(f"  Labels — old (1): {y_train.sum():,}  young (0): {(y_train==0).sum():,}")

    # ── Model save path ────────────────────────────────────────────────────
    save_path = os.path.join(args.data_dir, "black_box_mlp.pkl")
    if os.path.exists(save_path):
        print(f"\nBlack box already trained at {save_path}. Delete to retrain.")
        return

    # ── Class weights (handle imbalance) ───────────────────────────────────
    weights = class_weight.compute_class_weight(
        "balanced", classes=np.unique(y_train), y=y_train
    )
    class_weights_tensor = torch.tensor(weights, dtype=torch.float32).to(device)
    print(f"  Class weights: {weights}")

    # ── DataLoaders ─────────────────────────────────────────────────────────
    X_t = torch.tensor(X_ohe_train, dtype=torch.float32)
    y_t = torch.tensor(y_train, dtype=torch.long)
    X_v = torch.tensor(X_ohe_val, dtype=torch.float32)
    y_v = torch.tensor(y_val, dtype=torch.long)

    train_loader = DataLoader(
        TensorDataset(X_t, y_t),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
    )

    # ── Model ───────────────────────────────────────────────────────────────
    clf = BBMLPCLF(input_dim).to(device)
    n_params = sum(p.numel() for p in clf.parameters() if p.requires_grad)
    print(f"\nBBMLPCLF parameters: {n_params:,}")

    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
    optimizer = optim.Adam(clf.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=10)

    print(f"\nTraining for {args.epochs} epochs (with early stopping on val loss)...")
    best_val_loss = float("inf")
    best_state = None
    patience_no_improve = 0
    EARLY_STOP_PATIENCE = 30  # stop if val_loss doesn't improve for 30 epochs

    for epoch in range(1, args.epochs + 1):
        clf.train()
        epoch_loss = 0.0

        for batch_X, batch_y in train_loader:
            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad()
            outputs = clf(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(train_loader)

        # Validate every epoch for early stopping
        clf.eval()
        with torch.no_grad():
            X_v_dev = X_v.to(device)
            y_v_dev = y_v.to(device)
            val_out = clf(X_v_dev)
            val_loss = criterion(val_out, y_v_dev).item()
            preds = val_out.argmax(dim=1).cpu().numpy()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.clone() for k, v in clf.state_dict().items()}
            patience_no_improve = 0
        else:
            patience_no_improve += 1

        scheduler.step(val_loss)

        if epoch % 20 == 0 or epoch == 1:
            acc = accuracy_score(y_val, preds)
            old_recall = ((preds == 1) & (y_val == 1)).sum() / max((y_val == 1).sum(), 1)
            young_recall = ((preds == 0) & (y_val == 0)).sum() / max((y_val == 0).sum(), 1)
            print(
                f"  epoch {epoch:3d}: train_loss={avg_loss:.4f}  val_loss={val_loss:.4f}  "
                f"acc={acc:.3f}  recall(old={old_recall:.3f}, young={young_recall:.3f})"
            )

        if patience_no_improve >= EARLY_STOP_PATIENCE:
            print(f"\n  Early stopping at epoch {epoch} (no val improvement for {EARLY_STOP_PATIENCE} epochs)")
            break

    # ── Restore best model ───────────────────────────────────────────────────
    if best_state is not None:
        clf.load_state_dict(best_state)

    # ── Final evaluation ─────────────────────────────────────────────────────
    clf.eval()
    with torch.no_grad():
        val_preds = clf(X_v.to(device)).argmax(dim=1).cpu().numpy()
    acc = accuracy_score(y_val, val_preds)
    old_recall = ((val_preds == 1) & (y_val == 1)).sum() / max((y_val == 1).sum(), 1)
    young_recall = ((val_preds == 0) & (y_val == 0)).sum() / max((y_val == 0).sum(), 1)

    print(f"\nFinal val accuracy:     {acc:.4f}")
    print(f"  Recall old (1):      {old_recall:.4f}  n={(y_val==1).sum():,}")
    print(f"  Recall young (0):    {young_recall:.4f}  n={(y_val==0).sum():,}")

    # ── Save ─────────────────────────────────────────────────────────────────
    torch.save(clf.state_dict(), save_path)
    print(f"\nSaved black box classifier → {save_path}")


if __name__ == "__main__":
    main()
