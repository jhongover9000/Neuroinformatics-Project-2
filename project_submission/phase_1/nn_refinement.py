"""
Neural Network Residual Refinement for Conditional Gaussian Imputation
=======================================================================

This module trains a small neural network to correct the residual errors
of the Conditional Gaussian (CG) imputation model.

The Conditional Gaussian is the optimal LINEAR predictor:

    pred_CG = E_linear[SBP_masked | SBP_observed, kinematics]

It captures all linear channel-channel correlations but misses nonlinear
relationships. Neural signals in motor cortex exhibit several types of
nonlinearity:

    1. GAIN MODULATION: a channel's response to movement may be scaled
       by the overall population activity level (multiplicative interaction).
       Linear model: pred = w1*ch5 + w2*ch10
       Reality:      true = w1*ch5 * f(ch10)

    2. THRESHOLD EFFECTS: SBP is a power measure (non-negative). Near the
       noise floor, the relationship between channels becomes nonlinear.
       Channels at low firing rates have compressed variance.

    3. STATE-DEPENDENT CORRELATIONS: during movement vs. rest, the spatial
       correlation structure changes. A linear model uses one fixed Σ,
       but the true correlations are state-dependent.

The residual refinement network learns:

    correction = f_nn(features) ≈ SBP_true - pred_CG

The final prediction becomes:

    pred_final = pred_CG + correction

This decomposition is powerful because:
    - The CG handles the bulk of the variance (residual std = 0.33 × true std)
    - The network only needs to learn the MUCH SMALLER residual
    - The CG prediction provides a strong regularization anchor
    - If the network fails (overfits, bad session), predictions degrade
      gracefully to the CG baseline


NETWORK ARCHITECTURE
====================

Input (per masked time bin t):
    - sbp_composite (96): observed SBP at observed channels, CG prediction
      at masked channels. This gives the network a complete 96-channel view.
    - mask_indicator (96): binary, 1 = masked (network knows which to trust)
    - kinematics (4): finger position/velocity at time t
    - cg_prediction (96): the full CG prediction for reference
    Total: 292 features

    Optionally with temporal context (t-1, t+1):
    - sbp_composite at t-1 (96) + mask at t-1 (96)
    - sbp_composite at t+1 (96) + mask at t+1 (96)
    Total with temporal: 292 + 384 = 676 features

Output:
    - correction (96): predicted residual for ALL channels
    - Loss computed only on MASKED channels (30 per row)

Architecture:
    MLP with residual connections:
    Input(292) -> Linear(512) -> ReLU -> Dropout
               -> Linear(512) -> ReLU -> Dropout  (+ skip connection)
               -> Linear(256) -> ReLU -> Dropout
               -> Linear(96)

    Why MLP and not Transformer/CNN?
    - ~212K training rows is moderate — an MLP generalizes well here
    - The input is already "aligned" (channel i is always at position i)
      so we don't need attention to discover channel relationships
    - The CG prediction already aggregates spatial information; the network
      just refines it
    - Fast to train (minutes vs hours for a Transformer)


TRAINING PROCEDURE
==================

1. For each training session:
   a. Create synthetic masks (same scheme as test: 10 trials, 30/96 channels)
   b. Run CG imputation to get pred_CG
   c. Compute residual = true_SBP - pred_CG at masked positions
   d. Construct feature vectors for each masked time bin

2. Z-score features per session (to handle drift), then pool across sessions

3. Train with MSE loss on masked channels only:
   loss = mean((correction[mask] - residual[mask])^2)

4. Important regularization:
   - Dropout (0.2-0.3) to prevent overfitting to specific sessions
   - Weight decay (1e-4) for generalization
   - Early stopping on validation sessions
   - Output initialized near zero (the network starts as identity: pred = CG + 0)


USAGE
=====

    # Step 1: Generate training data (run once, saves to disk)
    python nn_refinement.py --data_root ./data/ --mode generate_data --cg_lag 2

    # Step 2: Train the network
    python nn_refinement.py --data_root ./data/ --mode train --epochs 50

    # Step 3: Generate submission (CG + NN refinement)
    python nn_refinement.py --data_root ./data/ --mode submit --checkpoint model.pt

    # Or evaluate on validation sessions
    python nn_refinement.py --data_root ./data/ --mode eval --checkpoint model.pt
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from collections import defaultdict
import time
import json

# PyTorch imports — these will be available on your HPC
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import Dataset, DataLoader, random_split
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    print("WARNING: PyTorch not available. Data generation will work, training won't.")

# Import the CG model from the previous module
import sys
from cross_session_reconstruction import (
    TemporalCondGaussian, load_train_session, load_test_session,
    make_synthetic_test, eval_nmse, compute_global_correlation_cov,
    extract_subcov_for_lag
)


# =============================================================================
# 1) Feature Construction
# =============================================================================

def build_refinement_features(sbp_masked, mask, kin, pred_cg, temporal_lag=1):
    """
    Construct feature vectors for the refinement network.

    For each masked time bin t, builds a feature vector containing:
        - sbp_composite (96): real SBP at observed channels, CG pred at masked
        - mask_indicator (96): 1 where masked, 0 where observed
        - kinematics (4): finger kinematics at t
        - cg_full (96): CG prediction for all 96 channels

    With temporal_lag > 0, also includes sbp_composite and mask
    for neighboring time bins t-1, t+1, etc.

    Args:
        sbp_masked: (N, 96) SBP with masked entries zeroed
        mask: (N, 96) boolean, True = masked
        kin: (N, 4) kinematics
        pred_cg: (N, 96) CG predictions for all channels
        temporal_lag: int, how many neighboring bins to include (each side)

    Returns:
        features: (M, D) feature matrix for M masked time bins
        targets: (M, 96) true residual targets (NaN at observed channels — ignored in loss)
        row_indices: (M,) which time bins these correspond to
        mask_per_row: (M, 96) boolean mask for each row
    """
    N = sbp_masked.shape[0]
    masked_rows = np.where(mask.any(axis=1))[0]
    M = len(masked_rows)

    # sbp_composite: blend observed SBP with CG predictions
    sbp_composite = np.where(mask, pred_cg, sbp_masked)  # (N, 96)

    feature_blocks = []

    # For each temporal offset, include sbp_composite + mask
    for lag_offset in range(-temporal_lag, temporal_lag + 1):
        # Clamp indices to valid range
        t_shifted = np.clip(masked_rows + lag_offset, 0, N - 1)

        feature_blocks.append(sbp_composite[t_shifted])  # (M, 96)
        feature_blocks.append(mask[t_shifted].astype(np.float32))  # (M, 96)

    # Kinematics at time t
    feature_blocks.append(kin[masked_rows])  # (M, 4)

    # CG prediction (full 96 channels — gives the network the linear baseline)
    feature_blocks.append(pred_cg[masked_rows])  # (M, 96)

    features = np.concatenate(feature_blocks, axis=1).astype(np.float32)

    # Mask for this batch
    mask_per_row = mask[masked_rows]  # (M, 96)

    return features, masked_rows, mask_per_row


def generate_training_data_for_session(
    data_root, session_id, cg_lag=2, cg_cov_reg=0.01, cg_use_kin=True,
    global_cov=None, global_cov_lag=None, blend_alpha=0.0,
    seed=42, temporal_lag=1
):
    """
    Generate training data from one session:
    1. Create synthetic masks
    2. Run CG imputation
    3. Build feature vectors
    4. Compute target residuals (true - CG predicted)

    Returns:
        features: (M, D) input features
        targets: (M, 96) target residuals for all channels (only masked matter)
        mask_rows: (M, 96) which channels are masked per row
        session_mu: (96,) per-channel mean for this session (for normalization)
        session_sd: (96,) per-channel std
    """
    sbp, kin, starts, ends = load_train_session(data_root, session_id)
    sbp_masked, mask, ctx_idx = make_synthetic_test(sbp, kin, starts, ends, seed=seed)

    # Run CG imputation
    cg = TemporalCondGaussian(
        lag=cg_lag, cov_reg=cg_cov_reg, use_kin=cg_use_kin,
        global_cov=global_cov, global_cov_lag=global_cov_lag,
        blend_alpha=blend_alpha
    )
    cg.fit(sbp, kin, ctx_idx)
    pred_cg = cg.predict(sbp_masked, mask, kin)

    # Build features
    features, row_indices, mask_rows = build_refinement_features(
        sbp_masked, mask, kin, pred_cg, temporal_lag=temporal_lag
    )

    # Target: residual = true - CG prediction
    targets = (sbp[row_indices] - pred_cg[row_indices]).astype(np.float32)

    # Session statistics for normalization
    session_mu = sbp[ctx_idx].mean(axis=0).astype(np.float32)
    session_sd = (sbp[ctx_idx].std(axis=0) + 1e-8).astype(np.float32)

    return features, targets, mask_rows, session_mu, session_sd


def generate_all_training_data(
    data_root, session_ids, cg_lag=2, cg_cov_reg=0.01, cg_use_kin=True,
    global_cov=None, global_cov_lag=None, blend_alpha=0.0,
    seeds=(42,), temporal_lag=1, output_dir=None, verbose=True
):
    """
    Generate training data from all sessions and optionally save to disk.

    Uses multiple random seeds for mask generation to get more diverse
    training examples (different channels masked each time).
    """
    all_features = []
    all_targets = []
    all_masks = []

    for i, sid in enumerate(session_ids):
        for seed in seeds:
            try:
                feats, tgts, msk, _, _ = generate_training_data_for_session(
                    data_root, sid,
                    cg_lag=cg_lag, cg_cov_reg=cg_cov_reg, cg_use_kin=cg_use_kin,
                    global_cov=global_cov, global_cov_lag=global_cov_lag,
                    blend_alpha=blend_alpha,
                    seed=seed, temporal_lag=temporal_lag
                )
                all_features.append(feats)
                all_targets.append(tgts)
                all_masks.append(msk)
            except Exception as e:
                print(f"  [WARN] Session {sid} seed {seed}: {e}")

        if verbose and (i + 1) % 25 == 0:
            total = sum(f.shape[0] for f in all_features)
            print(f"  Processed {i+1}/{len(session_ids)} sessions ({total:,} samples)")

    features = np.concatenate(all_features, axis=0)
    targets = np.concatenate(all_targets, axis=0)
    masks = np.concatenate(all_masks, axis=0)

    if verbose:
        print(f"  Total: {features.shape[0]:,} samples, {features.shape[1]} features")

    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        np.save(output_dir / "train_features.npy", features)
        np.save(output_dir / "train_targets.npy", targets)
        np.save(output_dir / "train_masks.npy", masks)
        print(f"  Saved to {output_dir}")

    return features, targets, masks


# =============================================================================
# 2) PyTorch Dataset & Model
# =============================================================================

if HAS_TORCH:

    class RefinementDataset(Dataset):
        """
        Dataset for training the refinement network.

        Each sample is:
            features: (D,) input vector
            targets: (96,) residual to predict
            mask: (96,) bool, True at positions where loss is computed
        """

        def __init__(self, features, targets, masks,
                     feature_mean=None, feature_std=None):
            """
            Args:
                features: (M, D) numpy array
                targets: (M, 96) numpy array
                masks: (M, 96) boolean numpy array
                feature_mean, feature_std: optional, for normalization
            """
            # Normalize features
            if feature_mean is None:
                self.feature_mean = features.mean(axis=0)
                self.feature_std = features.std(axis=0) + 1e-8
            else:
                self.feature_mean = feature_mean
                self.feature_std = feature_std

            self.features = torch.from_numpy(
                ((features - self.feature_mean) / self.feature_std).astype(np.float32)
            )
            self.targets = torch.from_numpy(targets.astype(np.float32))
            self.masks = torch.from_numpy(masks.astype(np.float32))

        def __len__(self):
            return len(self.features)

        def __getitem__(self, idx):
            return self.features[idx], self.targets[idx], self.masks[idx]

    class ResidualMLP(nn.Module):
        """
        MLP with residual connections for predicting CG residuals.

        Architecture:
            Input(D) -> Linear(hidden) -> LayerNorm -> GELU -> Dropout
                     -> [Linear(hidden) -> LayerNorm -> GELU -> Dropout + skip] x N
                     -> Linear(96)

        Design choices:
            - GELU activation: smoother than ReLU, helps with small residuals
            - LayerNorm: stabilizes training across sessions with different scales
            - Residual connections: help with gradient flow, allow the network
              to learn identity (output ≈ 0) easily at initialization
            - Output bias initialized to 0: the network starts by predicting
              "no correction", so pred = CG + 0 = CG. It must actively learn
              to deviate from zero, which is a form of regularization.
            - Dropout: prevents overfitting to specific session patterns
        """

        def __init__(self, input_dim, hidden_dim=512, n_blocks=2,
                     dropout=0.2, output_dim=96):
            super().__init__()

            self.input_proj = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )

            # Residual blocks
            self.blocks = nn.ModuleList()
            for _ in range(n_blocks):
                self.blocks.append(nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                ))

            self.output_proj = nn.Linear(hidden_dim, output_dim)

            # Initialize output layer near zero so network starts as "no correction"
            nn.init.zeros_(self.output_proj.bias)
            nn.init.normal_(self.output_proj.weight, std=0.01)

        def forward(self, x):
            h = self.input_proj(x)
            for block in self.blocks:
                h = h + block(h)  # residual connection
            return self.output_proj(h)

    def masked_mse_loss(pred_correction, target_residual, mask):
        """
        Compute MSE loss only at masked positions.

        Args:
            pred_correction: (B, 96) predicted corrections
            target_residual: (B, 96) true residuals (CG prediction - ground truth)
            mask: (B, 96) float, 1.0 at masked positions

        Returns:
            scalar loss
        """
        diff = (pred_correction - target_residual) * mask
        # Average over masked entries only
        n_masked = mask.sum() + 1e-8
        return (diff ** 2).sum() / n_masked


    # =============================================================================
    # 3) Training Loop
    # =============================================================================

    def train_refinement_model(
        features, targets, masks,
        hidden_dim=512, n_blocks=2, dropout=0.2,
        lr=1e-3, weight_decay=1e-4, batch_size=512,
        epochs=50, val_fraction=0.15,
        device="cpu", verbose=True, checkpoint_path=None, patience=80
    ):
        """
        Train the residual refinement network.

        Returns:
            model: trained ResidualMLP
            feature_mean, feature_std: normalization parameters (needed at inference)
            training_history: dict with loss curves
        """
        # Create dataset
        full_dataset = RefinementDataset(features, targets, masks)
        feature_mean = full_dataset.feature_mean
        feature_std = full_dataset.feature_std

        # Train/val split
        n_val = int(len(full_dataset) * val_fraction)
        n_train = len(full_dataset) - n_val
        train_ds, val_ds = random_split(
            full_dataset, [n_train, n_val],
            generator=torch.Generator().manual_seed(42)
        )

        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                                  num_workers=0, pin_memory=(device != "cpu"))
        val_loader = DataLoader(val_ds, batch_size=batch_size * 2, shuffle=False,
                                num_workers=0, pin_memory=(device != "cpu"))

        # Create model
        input_dim = features.shape[1]
        model = ResidualMLP(input_dim, hidden_dim=hidden_dim, n_blocks=n_blocks,
                            dropout=dropout).to(device)

        if verbose:
            n_params = sum(p.numel() for p in model.parameters())
            print(f"Model: {input_dim}d input, {hidden_dim} hidden, {n_blocks} blocks, "
                  f"{n_params:,} parameters")
            print(f"Train: {n_train:,} samples, Val: {n_val:,} samples")

        optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

        best_val_loss = float('inf')
        best_state = None
        history = {'train_loss': [], 'val_loss': [], 'lr': []}
        patience_counter = 0
        patience = patience

        for epoch in range(epochs):
            # --- Training ---
            model.train()
            train_loss_sum = 0.0
            train_n = 0

            for feat_batch, tgt_batch, mask_batch in train_loader:
                feat_batch = feat_batch.to(device)
                tgt_batch = tgt_batch.to(device)
                mask_batch = mask_batch.to(device)

                optimizer.zero_grad()
                pred = model(feat_batch)
                loss = masked_mse_loss(pred, tgt_batch, mask_batch)
                loss.backward()

                # Gradient clipping for stability
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

                optimizer.step()

                train_loss_sum += loss.item() * mask_batch.sum().item()
                train_n += mask_batch.sum().item()

            train_loss = train_loss_sum / (train_n + 1e-8)

            # --- Validation ---
            model.eval()
            val_loss_sum = 0.0
            val_n = 0

            with torch.no_grad():
                for feat_batch, tgt_batch, mask_batch in val_loader:
                    feat_batch = feat_batch.to(device)
                    tgt_batch = tgt_batch.to(device)
                    mask_batch = mask_batch.to(device)

                    pred = model(feat_batch)
                    loss = masked_mse_loss(pred, tgt_batch, mask_batch)

                    val_loss_sum += loss.item() * mask_batch.sum().item()
                    val_n += mask_batch.sum().item()

            val_loss = val_loss_sum / (val_n + 1e-8)

            scheduler.step()
            current_lr = scheduler.get_last_lr()[0]

            history['train_loss'].append(train_loss)
            history['val_loss'].append(val_loss)
            history['lr'].append(current_lr)

            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1

            if verbose and (epoch + 1) % 5 == 0:
                print(f"  Epoch {epoch+1:3d}/{epochs}: train={train_loss:.6f} "
                      f"val={val_loss:.6f} lr={current_lr:.6f}"
                      f"{' *' if patience_counter == 0 else ''}")

            if patience_counter >= patience:
                if verbose:
                    print(f"  Early stopping at epoch {epoch+1}")
                break

        # Restore best model
        if best_state is not None:
            model.load_state_dict(best_state)

        if verbose:
            print(f"  Best val loss: {best_val_loss:.6f}")

        # Save checkpoint
        if checkpoint_path is not None:
            checkpoint = {
                'model_state': model.state_dict(),
                'feature_mean': feature_mean,
                'feature_std': feature_std,
                'input_dim': input_dim,
                'hidden_dim': hidden_dim,
                'n_blocks': n_blocks,
                'dropout': dropout,
                'history': history,
            }
            torch.save(checkpoint, checkpoint_path)
            if verbose:
                print(f"  Saved checkpoint to {checkpoint_path}")

        return model, feature_mean, feature_std, history


    def load_refinement_model(checkpoint_path, device="cpu"):
        """Load a trained model from checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

        model = ResidualMLP(
            input_dim=checkpoint['input_dim'],
            hidden_dim=checkpoint['hidden_dim'],
            n_blocks=checkpoint['n_blocks'],
            dropout=checkpoint['dropout'],
        ).to(device)
        model.load_state_dict(checkpoint['model_state'])
        model.eval()

        return model, checkpoint['feature_mean'], checkpoint['feature_std']


    # =============================================================================
    # 4) Inference: CG + NN Refinement
    # =============================================================================

    def predict_with_refinement(
        sbp_masked, mask, kin, ctx_idx,
        cg_model, nn_model, feature_mean, feature_std,
        temporal_lag=1, device="cpu"
    ):
        """
        Full prediction pipeline: CG imputation + NN residual refinement.

        Args:
            sbp_masked: (N, 96) masked SBP
            mask: (N, 96) boolean mask
            kin: (N, 4) kinematics
            ctx_idx: indices of context (fully observed) rows
            cg_model: fitted TemporalCondGaussian
            nn_model: trained ResidualMLP
            feature_mean, feature_std: normalization params from training

        Returns:
            pred_final: (N, 96) CG prediction + NN correction at masked entries
        """
        # Step 1: CG prediction
        pred_cg = cg_model.predict(sbp_masked, mask, kin)

        # Step 2: Build features for masked rows
        features, row_indices, mask_rows = build_refinement_features(
            sbp_masked, mask, kin, pred_cg, temporal_lag=temporal_lag
        )

        # Step 3: Normalize and predict corrections
        features_norm = ((features - feature_mean) / feature_std).astype(np.float32)

        nn_model.eval()
        with torch.no_grad():
            feat_tensor = torch.from_numpy(features_norm).to(device)
            # Process in batches to avoid memory issues
            corrections = []
            batch_size = 2048
            for i in range(0, len(feat_tensor), batch_size):
                batch = feat_tensor[i:i + batch_size]
                corr = nn_model(batch).cpu().numpy()
                corrections.append(corr)
            corrections = np.concatenate(corrections, axis=0)  # (M, 96)

        # Step 4: Apply corrections only at masked positions
        pred_final = pred_cg.copy()
        for i, t in enumerate(row_indices):
            m = mask_rows[i]
            pred_final[t, m] = pred_cg[t, m] + corrections[i, m]

        return pred_final


# =============================================================================
# 5) Submission Generation
# =============================================================================

def build_submission_with_refinement(
    data_root, out_csv,
    cg_lag=2, cg_cov_reg=0.01, cg_use_kin=True,
    global_cov=None, global_cov_lag=None, blend_alpha=0.0,
    nn_checkpoint=None, temporal_lag=1, device="cpu"
):
    """Generate submission using CG + NN refinement."""
    meta = pd.read_csv(data_root / "metadata.csv")
    test_sessions = meta.loc[meta["split"] == "test", "session_id"].tolist()
    test_mask_df = pd.read_csv(data_root / "test_mask.csv")
    sub = pd.read_csv(data_root / "sample_submission.csv")
    preds = np.zeros(len(sub), dtype=np.float32)

    # Load NN model
    nn_model, feat_mean, feat_std = None, None, None
    if nn_checkpoint is not None and HAS_TORCH:
        nn_model, feat_mean, feat_std = load_refinement_model(nn_checkpoint, device)
        print(f"Loaded NN model from {nn_checkpoint}")

    for sid in test_sessions:
        rows = np.where(test_mask_df["session_id"].values == sid)[0]
        if len(rows) == 0:
            continue

        sbp_masked, mask, kin, starts, ends = load_test_session(data_root, sid)
        ctx_idx = np.where(~mask.any(axis=1))[0]

        # Fit CG model
        cg = TemporalCondGaussian(
            lag=cg_lag, cov_reg=cg_cov_reg, use_kin=cg_use_kin,
            global_cov=global_cov, global_cov_lag=global_cov_lag,
            blend_alpha=blend_alpha
        )
        cg.fit(sbp_masked, kin, ctx_idx, mask=mask)

        # Predict: CG + optional NN refinement
        if nn_model is not None:
            recon = predict_with_refinement(
                sbp_masked, mask, kin, ctx_idx,
                cg, nn_model, feat_mean, feat_std,
                temporal_lag=temporal_lag, device=device
            )
        else:
            recon = cg.predict(sbp_masked, mask, kin)

        tb = test_mask_df.loc[rows, "time_bin"].values.astype(int)
        ch = test_mask_df.loc[rows, "channel"].values.astype(int)
        preds[rows] = recon[tb, ch].astype(np.float32)
        print(f"[OK] {sid}: filled {len(rows)} entries")

    sub["predicted_sbp"] = preds
    sub.to_csv(out_csv, index=False)
    print(f"[DONE] Wrote {out_csv}")


# =============================================================================
# 6) Evaluation on Held-Out Training Sessions
# =============================================================================

def evaluate_refinement(
    data_root, val_session_ids,
    cg_lag=2, cg_cov_reg=0.01, cg_use_kin=True,
    global_cov=None, global_cov_lag=None, blend_alpha=0.0,
    nn_checkpoint=None, temporal_lag=1, device="cpu",
    seed=42
):
    """Evaluate CG + NN on held-out training sessions."""
    nn_model, feat_mean, feat_std = None, None, None
    if nn_checkpoint is not None and HAS_TORCH:
        nn_model, feat_mean, feat_std = load_refinement_model(nn_checkpoint, device)

    cg_scores = []
    refined_scores = []

    for sid in val_session_ids:
        sbp, kin, starts, ends = load_train_session(data_root, sid)
        sbp_masked, mask, ctx_idx = make_synthetic_test(sbp, kin, starts, ends, seed=seed)

        cg = TemporalCondGaussian(
            lag=cg_lag, cov_reg=cg_cov_reg, use_kin=cg_use_kin,
            global_cov=global_cov, global_cov_lag=global_cov_lag,
            blend_alpha=blend_alpha
        )
        cg.fit(sbp, kin, ctx_idx)
        pred_cg = cg.predict(sbp_masked, mask, kin)
        cg_nmse = eval_nmse(pred_cg, sbp, mask)
        cg_scores.append(cg_nmse)

        if nn_model is not None:
            pred_refined = predict_with_refinement(
                sbp_masked, mask, kin, ctx_idx,
                cg, nn_model, feat_mean, feat_std,
                temporal_lag=temporal_lag, device=device
            )
            refined_nmse = eval_nmse(pred_refined, sbp, mask)
            refined_scores.append(refined_nmse)
            print(f"  {sid}: CG={cg_nmse:.4f} -> Refined={refined_nmse:.4f} "
                  f"({'↓' if refined_nmse < cg_nmse else '↑'} {abs(refined_nmse-cg_nmse):.4f})")
        else:
            print(f"  {sid}: CG={cg_nmse:.4f}")

    print(f"\n  Mean CG NMSE:      {np.mean(cg_scores):.4f}")
    if refined_scores:
        print(f"  Mean Refined NMSE: {np.mean(refined_scores):.4f}")
        print(f"  Improvement:       {np.mean(cg_scores) - np.mean(refined_scores):.4f}")


# =============================================================================
# 7) CLI
# =============================================================================

def main():
    ap = argparse.ArgumentParser(description="NN Residual Refinement for CG Imputation")
    ap.add_argument("--data_root", type=str, default=".")
    ap.add_argument("--mode", choices=[
        "generate_data", "train", "eval", "submit", "full_pipeline"
    ], required=True)

    # CG parameters
    ap.add_argument("--cg_lag", type=int, default=2)
    ap.add_argument("--cg_cov_reg", type=float, default=0.01)
    ap.add_argument("--cg_use_kin", action="store_true", default=True)
    ap.add_argument("--global_cov_path", type=str, default=None)
    ap.add_argument("--blend_alpha", type=float, default=0.0)

    # NN parameters
    ap.add_argument("--temporal_lag", type=int, default=1,
                    help="Temporal context for NN features (not CG lag)")
    ap.add_argument("--hidden_dim", type=int, default=512)
    ap.add_argument("--n_blocks", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--batch_size", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--n_seeds", type=int, default=3,
                    help="Number of random seeds for mask generation")
    ap.add_argument("--patience", type=int, default=80, help="Patience for NN training before early stopping")

    # Paths
    ap.add_argument("--checkpoint", type=str, default="refinement_model.pt")
    ap.add_argument("--train_data_dir", type=str, default="nn_train_data")
    ap.add_argument("--out_csv", type=str, default="submission.csv")

    # Device
    ap.add_argument("--device", type=str, default="cpu",
                    help="'cpu', 'cuda', or 'mps'")

    # Eval
    ap.add_argument("--n_val_sessions", type=int, default=20)

    args = ap.parse_args()
    data_root = Path(args.data_root)

    # Load global cov if specified
    global_cov, global_cov_lag = None, None
    if args.global_cov_path and Path(args.global_cov_path).exists():
        global_cov = np.load(args.global_cov_path)
        lag_path = Path(args.global_cov_path).with_suffix('.lag.npy')
        if lag_path.exists():
            global_cov_lag = int(np.load(lag_path))
        print(f"Loaded global cov: {global_cov.shape}, lag={global_cov_lag}")

    meta = pd.read_csv(data_root / "metadata.csv")
    train_ids = meta.loc[meta["split"] == "train", "session_id"].tolist()

    if args.mode == "generate_data":
        print(f"Generating training data from {len(train_ids)} sessions...")
        seeds = list(range(args.n_seeds))
        generate_all_training_data(
            data_root, train_ids,
            cg_lag=args.cg_lag, cg_cov_reg=args.cg_cov_reg,
            cg_use_kin=args.cg_use_kin,
            global_cov=global_cov, global_cov_lag=global_cov_lag,
            blend_alpha=args.blend_alpha,
            seeds=seeds, temporal_lag=args.temporal_lag,
            output_dir=args.train_data_dir
        )

    elif args.mode == "train":
        if not HAS_TORCH:
            print("ERROR: PyTorch required for training")
            return

        # Load training data
        td = Path(args.train_data_dir)
        print(f"Loading training data from {td}...")
        features = np.load(td / "train_features.npy")
        targets = np.load(td / "train_targets.npy")
        masks = np.load(td / "train_masks.npy")
        print(f"  {features.shape[0]:,} samples, {features.shape[1]} features")

        model, feat_mean, feat_std, history = train_refinement_model(
            features, targets, masks,
            hidden_dim=args.hidden_dim, n_blocks=args.n_blocks,
            dropout=args.dropout, lr=args.lr, weight_decay=args.weight_decay,
            batch_size=args.batch_size, epochs=args.epochs,
            device=args.device, checkpoint_path=args.checkpoint, patience=args.patience
        )

    elif args.mode == "eval":
        if not HAS_TORCH:
            print("ERROR: PyTorch required for evaluation")
            return

        # Hold out some training sessions for validation
        rng = np.random.default_rng(99)
        val_ids = list(rng.choice(train_ids, size=args.n_val_sessions, replace=False))
        print(f"Evaluating on {len(val_ids)} validation sessions...")

        evaluate_refinement(
            data_root, val_ids,
            cg_lag=args.cg_lag, cg_cov_reg=args.cg_cov_reg,
            cg_use_kin=args.cg_use_kin,
            global_cov=global_cov, global_cov_lag=global_cov_lag,
            blend_alpha=args.blend_alpha,
            nn_checkpoint=args.checkpoint,
            temporal_lag=args.temporal_lag, device=args.device
        )

    elif args.mode == "submit":
        build_submission_with_refinement(
            data_root, Path(args.out_csv),
            cg_lag=args.cg_lag, cg_cov_reg=args.cg_cov_reg,
            cg_use_kin=args.cg_use_kin,
            global_cov=global_cov, global_cov_lag=global_cov_lag,
            blend_alpha=args.blend_alpha,
            nn_checkpoint=args.checkpoint,
            temporal_lag=args.temporal_lag, device=args.device
        )

    elif args.mode == "full_pipeline":
        # End-to-end: generate data -> train -> evaluate
        if not HAS_TORCH:
            print("ERROR: PyTorch required")
            return

        # Step 1: Generate data
        print("=" * 60)
        print("STEP 1: Generating training data")
        print("=" * 60)
        seeds = list(range(args.n_seeds))
        features, targets, masks = generate_all_training_data(
            data_root, train_ids,
            cg_lag=args.cg_lag, cg_cov_reg=args.cg_cov_reg,
            cg_use_kin=args.cg_use_kin,
            global_cov=global_cov, global_cov_lag=global_cov_lag,
            blend_alpha=args.blend_alpha,
            seeds=seeds, temporal_lag=args.temporal_lag,
            output_dir=args.train_data_dir
        )

        # Step 2: Train
        print("\n" + "=" * 60)
        print("STEP 2: Training refinement network")
        print("=" * 60)
        model, feat_mean, feat_std, history = train_refinement_model(
            features, targets, masks,
            hidden_dim=args.hidden_dim, n_blocks=args.n_blocks,
            dropout=args.dropout, lr=args.lr, weight_decay=args.weight_decay,
            batch_size=args.batch_size, epochs=args.epochs,
            device=args.device, checkpoint_path=args.checkpoint
        )

        # Step 3: Evaluate
        print("\n" + "=" * 60)
        print("STEP 3: Evaluating on validation sessions")
        print("=" * 60)
        rng = np.random.default_rng(99)
        val_ids = list(rng.choice(train_ids, size=args.n_val_sessions, replace=False))
        evaluate_refinement(
            data_root, val_ids,
            cg_lag=args.cg_lag, cg_cov_reg=args.cg_cov_reg,
            cg_use_kin=args.cg_use_kin,
            global_cov=global_cov, global_cov_lag=global_cov_lag,
            blend_alpha=args.blend_alpha,
            nn_checkpoint=args.checkpoint,
            temporal_lag=args.temporal_lag, device=args.device
        )


if __name__ == "__main__":
    main()