"""
Session-Conditioned MAE + Regularization
================================================================================

DATA PIPELINE (reads from prepare_data.py cache):
    1. Reads pre-cached trial .npz files from prepared/trials/
    2. Trains on drift-subtracted RESIDUALS (not raw SBP)
    3. Variable-length windows — no trial truncation
    4. Uses chronological splits from prepared/splits.json
    5. Collate function handles variable-length batching via padding
 
MODEL ARCHITECTURE:
    1. Relative positional bias in attention (ALiBi-style) so the model
       generalises to window lengths it hasn't seen at training time and
       attends more strongly to nearby time bins
    2. Per-channel linear embedding layer: each of the 96 channels gets a
       learned projection, replacing the flat concatenation.  This lets the
       model learn channel identity and spatial relationships.
    3. Temporal convolution stem before the transformer, capturing local
       temporal structure (autocorr ~ 0.53 at lag 1) that pure attention
       can miss.
 
INFERENCE PIPELINE:
    1. Load test session + pre-computed drift from prepared/drift/
    2. Subtract drift → residual
    3. Z-score residual using observed-bin stats
    4. Run MAE on each masked block with context
    5. Un-z-score → add drift back
    6. Observed entries are not modified (so only the masked entries are modified)

"""

import argparse
import json
import math
import time
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torch.optim as optim
    from torch.utils.data import Dataset, DataLoader
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    print("ERROR: PyTorch required.")


# =============================================================================
# 1)  I/O Helpers
# =============================================================================

def load_test_session(data_root, sid):
    d = data_root / "test"
    sbp_m = np.load(d / f"{sid}_sbp_masked.npy").astype(np.float64)
    mask  = np.load(d / f"{sid}_mask.npy").astype(bool)
    kin   = np.load(d / f"{sid}_kinematics.npy").astype(np.float64)
    ti    = np.load(d / f"{sid}_trial_info.npz")
    return sbp_m, mask, kin, ti["start_bins"].astype(int), ti["end_bins"].astype(int)


def load_train_session(data_root, sid):
    d = data_root / "train"
    sbp = np.load(d / f"{sid}_sbp.npy").astype(np.float64)
    kin = np.load(d / f"{sid}_kinematics.npy").astype(np.float64)
    ti  = np.load(d / f"{sid}_trial_info.npz")
    return sbp, kin, ti["start_bins"].astype(int), ti["end_bins"].astype(int)


def find_masked_blocks(mask):
    """Find contiguous blocks of masked time bins."""
    masked_bins = np.where(mask.any(axis=1))[0]
    if len(masked_bins) == 0:
        return []
    blocks, bs = [], masked_bins[0]
    for i in range(1, len(masked_bins)):
        if masked_bins[i] != masked_bins[i - 1] + 1:
            blocks.append((bs, masked_bins[i - 1] + 1))
            bs = masked_bins[i]
    blocks.append((bs, masked_bins[-1] + 1))
    return blocks


# =============================================================================
# 2)  Cache-Based Dataset
# =============================================================================

if HAS_TORCH:

    class CachedTrialDataset(Dataset):
        """
        Reads pre-cached trial windows from prepare_data.py output.

        v4 additions:
        - Returns session_mu and session_sigma as session conditioning
        - Stronger augmentation: more noise, gain jitter, extra channel dropout
        - Augments the number of masked channels slightly (±5)
        """

        def __init__(self, manifest_df, trials_dir, n_mask_channels=30,
                     max_window=512, augment=True,
                     noise_std=0.12, gain_std=0.06, extra_mask_range=(5, 15)):
            self.trials_dir = Path(trials_dir)
            self.n_mask_channels = n_mask_channels
            self.augment = augment
            self.noise_std = noise_std
            self.gain_std = gain_std
            self.extra_mask_range = extra_mask_range

            self.records = manifest_df[
                manifest_df["window_len"] <= max_window
            ].reset_index(drop=True)

            print(f"    CachedTrialDataset: {len(self.records)} trials "
                  f"(max_window={max_window}, augment={augment})")

        def __len__(self):
            return len(self.records)

        def __getitem__(self, idx):
            row = self.records.iloc[idx]
            trial_file = self.trials_dir / row["cache_file"]
            data = np.load(trial_file)

            residual_z = data["residual_window"]   # (W, 96) float32
            kin        = data["kin_window"]         # (W, 4)  float32
            var        = data["var"]                # (96,)   float32
            trial_off  = int(data["trial_offset"])
            trial_len  = int(data["trial_len"])
            window_len = int(data["window_len"])

            # Session conditioning: mu and sigma from the cache
            session_mu    = data["session_mu"]     # (96,) float32
            session_sigma = data["session_sigma"]  # (96,) float32

            W, C = residual_z.shape
            rng = np.random.default_rng()

            # ── Dynamic masking ─────────────────────────────────────────────
            channel_mask = np.zeros((W, C), dtype=bool)
            trial_end = min(trial_off + trial_len, W)

            # Optionally vary the number of masked channels (augmentation)
            n_mask = self.n_mask_channels
            if self.augment:
                n_mask = rng.integers(25, 36)  # 25-35 instead of always 30

            for t in range(trial_off, trial_end):
                chs = rng.choice(C, size=min(n_mask, C), replace=False)
                channel_mask[t, chs] = True

            # ── Augmentation ────────────────────────────────────────────────
            if self.augment:
                # Additive Gaussian noise on all positions
                noise = rng.normal(0, self.noise_std,
                                   size=(W, C)).astype(np.float32)
                noise[channel_mask] = 0.0
                residual_z = residual_z + noise

                # Per-channel gain jitter
                gain = rng.normal(1.0, self.gain_std,
                                  size=(1, C)).astype(np.float32)
                residual_z = residual_z * gain

                # Extra random channel dropout on OBSERVED bins
                # (makes the model robust to missing spatial context)
                n_extra = rng.integers(*self.extra_mask_range)
                extra_chs = rng.choice(C, size=n_extra, replace=False)
                for t in range(W):
                    if not channel_mask[t].any():
                        # This is a context bin — randomly drop some channels
                        if rng.random() < 0.3:  # 30% of context bins
                            residual_z[t, extra_chs] = 0.0

            # ── Create masked input ─────────────────────────────────────────
            sbp_input = residual_z.copy()
            sbp_input[channel_mask] = 0.0

            return {
                "sbp_input":     torch.from_numpy(sbp_input),        # (W, 96)
                "channel_mask":  torch.from_numpy(channel_mask),     # (W, 96)
                "kin":           torch.from_numpy(kin),              # (W, 4)
                "target":        torch.from_numpy(residual_z),       # (W, 96)
                "var":           torch.from_numpy(var),              # (96,)
                "session_mu":    torch.from_numpy(session_mu),       # (96,)
                "session_sigma": torch.from_numpy(session_sigma),    # (96,)
                "window_len":    window_len,
                "trial_offset":  trial_off,
                "trial_len":     trial_len,
            }


    def collate_variable_length(batch):
        """
        Collate variable-length windows, padding to batch max.
        v4: also collates session_mu and session_sigma.
        """
        max_len = max(item["window_len"] for item in batch)
        B = len(batch)
        C = 96

        sbp_input    = torch.zeros(B, max_len, C)
        channel_mask = torch.zeros(B, max_len, C, dtype=torch.bool)
        kin          = torch.zeros(B, max_len, 4)
        target       = torch.zeros(B, max_len, C)
        pad_mask     = torch.ones(B, max_len, dtype=torch.bool)
        var          = torch.zeros(B, C)
        session_mu   = torch.zeros(B, C)
        session_sigma = torch.zeros(B, C)

        for i, item in enumerate(batch):
            wl = item["window_len"]
            sbp_input[i, :wl]    = item["sbp_input"]
            channel_mask[i, :wl] = item["channel_mask"]
            kin[i, :wl]          = item["kin"]
            target[i, :wl]       = item["target"]
            pad_mask[i, :wl]     = False
            var[i]               = item["var"]
            session_mu[i]        = item["session_mu"]
            session_sigma[i]     = item["session_sigma"]

        return (sbp_input, channel_mask, kin, target, pad_mask,
                var, session_mu, session_sigma)


    # =========================================================================
    # 3)  Model Architecture
    # =========================================================================

    class TemporalConvStem(nn.Module):
        """
        1-D convolutional stem that captures local temporal patterns before
        the transformer.

        Why: The channel autocorrelation at lag 1 is ~0.53, meaning nearby
        time bins carry substantial predictive information.  Pure self-attention
        can learn this, but a conv stem provides an efficient inductive bias
        for local temporal structure, freeing the transformer to focus on
        longer-range dependencies.

        Architecture: two layers of 1-D depthwise-separable convolutions
        along the time axis, preserving sequence length.
        """

        def __init__(self, d_model, kernel_size=20, dropout=0.1):
            super().__init__()
            padding = kernel_size // 2
            self.conv = nn.Sequential(
                # Depthwise conv along time
                nn.Conv1d(d_model, d_model, kernel_size, padding=padding,
                          groups=d_model, bias=False),
                nn.BatchNorm1d(d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                # Pointwise mixing
                nn.Conv1d(d_model, d_model, 1, bias=False),
                nn.BatchNorm1d(d_model),
                nn.GELU(),
                nn.Dropout(dropout),
            )

        def forward(self, x):
            """x: (B, T, d_model) -> (B, T, d_model)"""
            # Conv1d expects (B, C, T)
            residual = x
            out = self.conv(x.transpose(1, 2)).transpose(1, 2)
            return out + residual  # residual connection


    class ChannelProjection(nn.Module):
        """
        Per-channel linear embedding: each channel gets its own learned
        projection from scalar → d_ch, then all channels are concatenated
        and projected to d_model.

        This replaces the flat 96-dim concatenation and lets the model learn
        channel identity implicitly — channels that behave similarly on the
        array will learn similar projections.
        """

        def __init__(self, n_channels=96, d_ch=4, d_model=256, dropout=0.1):
            super().__init__()
            self.n_channels = n_channels
            self.d_ch = d_ch

            # Per-channel projection: (96,) → (96, d_ch) via grouped linear
            # Implemented as a single linear with reshape for efficiency
            self.channel_embed = nn.Linear(n_channels, n_channels * d_ch)
            self.channel_norm = nn.LayerNorm(n_channels * d_ch)

            # Mask embedding: per-channel binary → (96, 1) → projected
            self.mask_embed = nn.Linear(n_channels, d_model // 4)

            # Kinematics projection
            self.kin_embed = nn.Linear(4, d_model // 4)

            # Final merge
            total_dim = n_channels * d_ch + d_model // 4 + d_model // 4
            self.merge = nn.Sequential(
                nn.Linear(total_dim, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Dropout(dropout),
            )

        def forward(self, sbp_input, mask_float, kin):
            """
            Args:
                sbp_input:  (B, T, 96)
                mask_float: (B, T, 96)
                kin:        (B, T, 4)
            Returns:
                (B, T, d_model)
            """
            ch_emb = self.channel_norm(
                self.channel_embed(sbp_input)
            )  # (B, T, 96*d_ch)
            mask_emb = self.mask_embed(mask_float)  # (B, T, d_model//4)
            kin_emb = self.kin_embed(kin)            # (B, T, d_model//4)

            return self.merge(torch.cat([ch_emb, mask_emb, kin_emb], dim=-1))


    class ALiBiPositionalBias(nn.Module):
        """
        Attention with Linear Biases (ALiBi) for positional encoding.

        Instead of additive sinusoidal embeddings, ALiBi adds a linear
        distance penalty directly to attention scores.  Benefits:
        - Generalises to sequence lengths unseen during training
        - Naturally makes attention decay with distance (good temporal prior)
        - No learned positional parameters

        Each attention head gets a different slope, so some heads attend
        locally (steep slope) and others globally (shallow slope).
        """

        def __init__(self, n_heads, max_len=1024):
            super().__init__()
            # Slopes: geometric sequence from 2^(-8/n_heads) to 2^(-8)
            # This gives a mix of local and global attention heads
            closest_power_of_2 = 2 ** math.floor(math.log2(n_heads))
            base = 2 ** (-(2 ** -(math.log2(closest_power_of_2) - 3)))
            slopes = torch.tensor([
                base ** (i + 1) for i in range(closest_power_of_2)
            ])
            if closest_power_of_2 < n_heads:
                extra_base = 2 ** (-(2 ** -(math.log2(2 * closest_power_of_2) - 3)))
                extra_slopes = torch.tensor([
                    extra_base ** (2 * (i + 1) - 1)
                    for i in range(n_heads - closest_power_of_2)
                ])
                slopes = torch.cat([slopes, extra_slopes])

            # Pre-compute bias matrix for max_len
            positions = torch.arange(max_len)
            # Relative distance matrix: (max_len, max_len)
            rel_dist = (positions.unsqueeze(0) - positions.unsqueeze(1)).abs().float()
            # (n_heads, max_len, max_len)
            bias = -slopes.unsqueeze(1).unsqueeze(1) * rel_dist.unsqueeze(0)
            self.register_buffer("bias", bias)

        def forward(self, seq_len):
            """Returns (n_heads, seq_len, seq_len) bias to add to attention."""
            return self.bias[:, :seq_len, :seq_len]


    class TransformerLayerWithALiBi(nn.Module):
        """
        Standard pre-norm transformer encoder layer, but accepts an external
        attention bias (from ALiBi) added to the attention scores.
        """

        def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
            super().__init__()
            self.n_heads = n_heads
            self.d_head = d_model // n_heads

            self.norm1 = nn.LayerNorm(d_model)
            self.norm2 = nn.LayerNorm(d_model)

            self.qkv = nn.Linear(d_model, 3 * d_model)
            self.out_proj = nn.Linear(d_model, d_model)

            self.ff = nn.Sequential(
                nn.Linear(d_model, d_ff),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_ff, d_model),
                nn.Dropout(dropout),
            )
            self.attn_drop = nn.Dropout(dropout)
            self.ff_drop = nn.Dropout(dropout)

        def forward(self, x, alibi_bias=None, key_padding_mask=None):
            """
            Args:
                x: (B, T, d_model)
                alibi_bias: (n_heads, T, T) additive bias for attention
                key_padding_mask: (B, T) bool, True = padded (ignore)
            """
            B, T, D = x.shape

            # Pre-norm self-attention
            h = self.norm1(x)
            qkv = self.qkv(h).reshape(B, T, 3, self.n_heads, self.d_head)
            q, k, v = qkv.unbind(dim=2)  # each: (B, T, n_heads, d_head)

            # Attention scores: (B, n_heads, T, T)
            q = q.transpose(1, 2)  # (B, n_heads, T, d_head)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)

            scale = self.d_head ** -0.5
            attn = torch.matmul(q, k.transpose(-2, -1)) * scale  # (B, nh, T, T)

            # Add ALiBi positional bias
            if alibi_bias is not None:
                attn = attn + alibi_bias.unsqueeze(0)  # broadcast over batch

            # Apply padding mask
            if key_padding_mask is not None:
                # key_padding_mask: (B, T) -> (B, 1, 1, T)
                mask_val = key_padding_mask.unsqueeze(1).unsqueeze(2)
                attn = attn.masked_fill(mask_val, float("-inf"))

            attn = F.softmax(attn, dim=-1)
            attn = self.attn_drop(attn)

            out = torch.matmul(attn, v)  # (B, n_heads, T, d_head)
            out = out.transpose(1, 2).reshape(B, T, D)
            out = self.out_proj(out)

            x = x + self.ff_drop(out)

            # Pre-norm feedforward
            x = x + self.ff(self.norm2(x))

            return x


    class SessionConditioner(nn.Module):
        """
        Projects session-level statistics (mu, sigma) into a d_model-sized
        bias that is added to the transformer representation at every time step.

        This gives the model a "session fingerprint" — it knows the amplitude
        profile and per-channel variability of the current session, enabling
        adaptive reconstruction.

        Input: session_mu (B, 96) + session_sigma (B, 96) = 192 dims
        Output: (B, 1, d_model) bias vector, broadcast across time
        """

        def __init__(self, n_channels=96, d_model=256, dropout=0.1):
            super().__init__()
            input_dim = n_channels * 2  # mu + sigma
            self.net = nn.Sequential(
                nn.Linear(input_dim, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, d_model),
                nn.LayerNorm(d_model),
            )

        def forward(self, session_mu, session_sigma):
            """
            Args:
                session_mu:    (B, 96)
                session_sigma: (B, 96)
            Returns:
                (B, 1, d_model) session bias
            """
            x = torch.cat([session_mu, session_sigma], dim=-1)  # (B, 192)
            return self.net(x).unsqueeze(1)  # (B, 1, d_model)


    class DriftAwareMAE(nn.Module):
        """
        Masked Autoencoder v4 with session conditioning & stronger regularisation.

        Changes from v3:
        1. SessionConditioner: projects (mu, sigma) → bias added after conv stem
        2. Stochastic depth: randomly drops transformer layers during training
        3. Wider conv stem kernel (11 vs 7)
        4. Smaller defaults: d_model=192, n_layers=5, d_ff=768
        """

        def __init__(self, d_model=192, n_heads=8, n_layers=5,
                     d_ff=768, dropout=0.2, d_ch=4, max_len=512,
                     stochastic_depth=0.1):
            super().__init__()
            self.d_model = d_model
            self.n_heads = n_heads
            self.n_layers = n_layers
            self.stochastic_depth = stochastic_depth

            # Input embedding
            self.input_proj = ChannelProjection(
                n_channels=96, d_ch=d_ch, d_model=d_model, dropout=dropout
            )

            # Session conditioning
            self.session_cond = SessionConditioner(
                n_channels=96, d_model=d_model, dropout=dropout
            )

            # Temporal conv stem (wider kernel for v4)
            self.conv_stem = TemporalConvStem(
                d_model, kernel_size=11, dropout=dropout
            )

            # ALiBi positional bias
            self.alibi = ALiBiPositionalBias(n_heads, max_len=max_len)

            # Transformer layers
            self.layers = nn.ModuleList([
                TransformerLayerWithALiBi(d_model, n_heads, d_ff, dropout)
                for _ in range(n_layers)
            ])
            self.final_norm = nn.LayerNorm(d_model)

            # Output head with skip from input
            input_dim = 96 + 96 + 4  # sbp + mask + kin
            self.output_head = nn.Sequential(
                nn.Linear(d_model + input_dim, d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, d_model // 2),
                nn.GELU(),
                nn.Linear(d_model // 2, 96),
            )

            nn.init.zeros_(self.output_head[-1].bias)
            nn.init.normal_(self.output_head[-1].weight, std=0.01)

        def forward(self, sbp_input, mask, kin, pad_mask=None,
                    session_mu=None, session_sigma=None):
            """
            Args:
                sbp_input:     (B, T, 96)
                mask:          (B, T, 96) bool
                kin:           (B, T, 4)
                pad_mask:      (B, T) bool, True = padding
                session_mu:    (B, 96) or None
                session_sigma: (B, 96) or None
            Returns:
                pred: (B, T, 96)
            """
            B, T, C = sbp_input.shape
            mask_float = mask.float()

            # Input projection
            h = self.input_proj(sbp_input, mask_float, kin)

            # Add session conditioning bias
            if session_mu is not None and session_sigma is not None:
                session_bias = self.session_cond(session_mu, session_sigma)
                h = h + session_bias  # (B, T, d_model) + (B, 1, d_model)

            # Local temporal features
            h = self.conv_stem(h)

            # ALiBi bias
            alibi_bias = self.alibi(T)

            # Transformer layers with stochastic depth
            for i, layer in enumerate(self.layers):
                if self.training and self.stochastic_depth > 0:
                    # Linear increase in drop probability
                    drop_prob = self.stochastic_depth * (i + 1) / self.n_layers
                    if torch.rand(1).item() < drop_prob:
                        continue  # skip this layer
                h = layer(h, alibi_bias=alibi_bias, key_padding_mask=pad_mask)
            h = self.final_norm(h)

            # Skip connection from raw input
            raw_input = torch.cat([sbp_input, mask_float, kin], dim=-1)
            h = torch.cat([h, raw_input], dim=-1)

            pred = self.output_head(h)
            return pred


    # =========================================================================
    # 4)  Loss Function
    # =========================================================================

    def nmse_aware_loss(pred, target, channel_mask, pad_mask=None,
                        channel_var=None, obs_weight=0.1):
        """
        NMSE-aware loss matching the competition metric.

        Primary: MSE at masked positions, weighted by 1/channel_variance
        Auxiliary: MSE at observed positions (lower weight, regularisation)
        """
        diff = pred - target

        if pad_mask is not None:
            valid = (~pad_mask).unsqueeze(-1).expand_as(diff)  # (B, T, 96)
        else:
            valid = torch.ones_like(diff, dtype=torch.bool)

        mask_f = channel_mask.float() * valid.float()
        obs_f  = (~channel_mask).float() * valid.float()

        if channel_var is not None:
            inv_var = 1.0 / (channel_var.unsqueeze(1) + 1e-8)  # (B, 1, 96)
            weighted_sq = diff ** 2 * inv_var
        else:
            weighted_sq = diff ** 2

        masked_loss = (weighted_sq * mask_f).sum() / (mask_f.sum() + 1e-8)
        obs_loss    = (weighted_sq * obs_f).sum()  / (obs_f.sum()  + 1e-8)

        return masked_loss + obs_weight * obs_loss


    # =========================================================================
    # 5)  Training
    # =========================================================================

    def train_mae_v4(
        data_root, split_name="difficulty_aware",
        d_model=192, n_heads=8, n_layers=5, d_ff=768,
        d_ch=4, dropout=0.2, stochastic_depth=0,
        max_window=512, n_mask_channels=30,
        batch_size=32, lr=3e-4, weight_decay=1e-4,
        epochs=200, warmup_epochs=8, obs_weight=0.1,
        device="cpu", checkpoint_path=None, verbose=True,
    ):
        prepared = data_root / "prepared"
        manifest = pd.read_csv(prepared / "manifest.csv")
        trials_dir = prepared / "trials"

        # Load split assignment
        with open(prepared / "splits.json") as f:
            splits = json.load(f)

        if split_name not in splits:
            available = list(splits.keys())
            raise ValueError(f"Split '{split_name}' not found. Available: {available}")

        assignment = splits[split_name]
        train_sids = {s for s, v in assignment.items() if v == "train"}
        val_sids   = {s for s, v in assignment.items() if v == "val"}

        train_manifest = manifest[manifest["session_id"].isin(train_sids)]
        val_manifest   = manifest[manifest["session_id"].isin(val_sids)]

        print(f"Split '{split_name}': {len(train_sids)} train sessions, "
              f"{len(val_sids)} val sessions")
        print(f"  Train trials: {len(train_manifest)}, Val trials: {len(val_manifest)}")

        # Build datasets (v4: stronger augmentation)
        train_ds = CachedTrialDataset(
            train_manifest, trials_dir,
            n_mask_channels=n_mask_channels,
            max_window=max_window, augment=False,
            # noise_std=0, gain_std=0, extra_mask_range=(0,1),
        )
        val_ds = CachedTrialDataset(
            val_manifest, trials_dir,
            n_mask_channels=n_mask_channels,
            max_window=max_window, augment=False,
        )

        train_loader = DataLoader(
            train_ds, batch_size=batch_size, shuffle=True,
            num_workers=8, pin_memory=(device != "cpu"),
            persistent_workers=True,
            collate_fn=collate_variable_length,
        )
        val_loader = DataLoader(
            val_ds, batch_size=batch_size * 2, shuffle=False,
            num_workers=8, pin_memory=(device != "cpu"),
            persistent_workers=True,
            collate_fn=collate_variable_length,
        )

        # Model (v4: smaller + session conditioning + stochastic depth)
        model = DriftAwareMAE(
            d_model=d_model, n_heads=n_heads, n_layers=n_layers,
            d_ff=d_ff, d_ch=d_ch, dropout=dropout,
            max_len=max_window + 64,
            stochastic_depth=stochastic_depth,
        ).to(device)

        n_params = sum(p.numel() for p in model.parameters())
        print(f"  Model: {n_params:,} parameters")

        optimizer = optim.AdamW(model.parameters(), lr=lr,
                                weight_decay=weight_decay)

        def lr_schedule(epoch):
            if epoch < warmup_epochs:
                return (epoch + 1) / warmup_epochs
            progress = (epoch - warmup_epochs) / max(1, epochs - warmup_epochs)
            return max(0.01, 0.5 * (1 + math.cos(math.pi * progress)))

        scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_schedule)

        best_val_loss = float("inf")
        best_state = None
        patience_counter = 0
        patience = 100  # more patience with stronger regularisation

        for epoch in range(epochs):
            t0 = time.time()

            # ── Train ───────────────────────────────────────────────────────
            model.train()
            train_loss_sum = 0.0
            train_batches  = 0

            for batch_data in train_loader:
                (sbp_in, ch_mask, kin, target, pad_mask,
                 var, sess_mu, sess_sigma) = batch_data

                sbp_in     = sbp_in.to(device)
                ch_mask    = ch_mask.to(device)
                kin        = kin.to(device)
                target     = target.to(device)
                pad_mask   = pad_mask.to(device)
                var        = var.to(device)
                sess_mu    = sess_mu.to(device)
                sess_sigma = sess_sigma.to(device)

                optimizer.zero_grad()
                pred = model(sbp_in, ch_mask, kin, pad_mask,
                             session_mu=sess_mu, session_sigma=sess_sigma)
                loss = nmse_aware_loss(pred, target, ch_mask, pad_mask,
                                       channel_var=var, obs_weight=obs_weight)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

                train_loss_sum += loss.item()
                train_batches  += 1

            train_loss = train_loss_sum / max(train_batches, 1)

            # ── Validate ────────────────────────────────────────────────────
            model.eval()
            val_loss_sum = 0.0
            val_batches  = 0

            with torch.no_grad():
                for batch_data in val_loader:
                    (sbp_in, ch_mask, kin, target, pad_mask,
                     var, sess_mu, sess_sigma) = batch_data

                    sbp_in     = sbp_in.to(device)
                    ch_mask    = ch_mask.to(device)
                    kin        = kin.to(device)
                    target     = target.to(device)
                    pad_mask   = pad_mask.to(device)
                    var        = var.to(device)
                    sess_mu    = sess_mu.to(device)
                    sess_sigma = sess_sigma.to(device)

                    pred = model(sbp_in, ch_mask, kin, pad_mask,
                                 session_mu=sess_mu, session_sigma=sess_sigma)
                    loss = nmse_aware_loss(pred, target, ch_mask, pad_mask,
                                           channel_var=var, obs_weight=obs_weight)
                    val_loss_sum += loss.item()
                    val_batches  += 1

            val_loss = val_loss_sum / max(val_batches, 1)
            scheduler.step()
            elapsed = time.time() - t0

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = {k: v.cpu().clone()
                              for k, v in model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1

            if verbose and (epoch + 1) % 5 == 0:
                lr_now = optimizer.param_groups[0]["lr"]
                star = " *" if patience_counter == 0 else ""
                print(f"  Epoch {epoch+1:3d}/{epochs}: "
                      f"train={train_loss:.6f} val={val_loss:.6f} "
                      f"lr={lr_now:.6f} ({elapsed:.1f}s){star}")

            if patience_counter >= patience:
                print(f"  Early stopping at epoch {epoch + 1}")
                break

        if best_state:
            model.load_state_dict(best_state)
        print(f"  Best val loss: {best_val_loss:.6f}")

        if checkpoint_path:
            torch.save({
                "model_state": model.state_dict(),
                "d_model": d_model, "n_heads": n_heads,
                "n_layers": n_layers, "d_ff": d_ff,
                "d_ch": d_ch, "dropout": dropout,
                "max_window": max_window,
                "split_name": split_name,
                "best_val_loss": best_val_loss,
                "stochastic_depth": stochastic_depth,
            }, checkpoint_path)
            print(f"  Saved to {checkpoint_path}")

        return model


    def load_mae_v4(checkpoint_path, device="cpu"):
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model = DriftAwareMAE(
            d_model=ckpt["d_model"], n_heads=ckpt["n_heads"],
            n_layers=ckpt["n_layers"], d_ff=ckpt["d_ff"],
            d_ch=ckpt.get("d_ch", 4), dropout=ckpt["dropout"],
            max_len=ckpt.get("max_window", 512) + 64,
            stochastic_depth=ckpt.get("stochastic_depth", 0.1),
        ).to(device)
        model.load_state_dict(ckpt["model_state"])
        model.eval()
        return model, ckpt


    # =========================================================================
    # 6)  Drift-Aware Inference
    # =========================================================================

    def predict_session(model, data_root, sid, device="cpu",
                        max_window=512, context_margin=64):
        """
        Full drift-aware inference pipeline for one test session.

        Steps:
            1. Load test session + pre-computed drift
            2. Subtract drift → residual
            3. Z-score residual from observed bins
            4. Run MAE on each masked block with context
            5. Un-z-score → add drift back
            6. Observed entries stay EXACTLY as input
        """
        prepared = data_root / "prepared"

        # ── Load data ───────────────────────────────────────────────────────
        sbp_m, mask, kin, starts, ends = load_test_session(data_root, sid)
        N, C = sbp_m.shape

        # Load pre-computed drift and stats
        drift_path = prepared / "drift" / f"{sid}_drift.npy"
        stats_path = prepared / "drift" / f"{sid}_stats.npz"

        if drift_path.exists():
            drift = np.load(drift_path).astype(np.float64)
            stats = np.load(stats_path)
            obs_mu = stats["mu"].astype(np.float64)
            obs_sigma = stats["sigma"].astype(np.float64)
        else:
            # Fallback: compute drift on the fly
            print(f"  Warning: no cached drift for {sid}, computing on the fly")
            drift = np.zeros((N, C), dtype=np.float64)
            unmasked_bins = ~mask.any(axis=1)
            obs_mu = sbp_m[unmasked_bins].mean(axis=0)
            obs_sigma = sbp_m[unmasked_bins].std(axis=0) + 1e-8

        # ── Subtract drift → residual ──────────────────────────────────────
        residual = sbp_m - drift  # (N, 96)

        # Z-score the residual using stats from observed (unmasked) bins
        unmasked_bins = ~mask.any(axis=1)
        res_obs = residual[unmasked_bins]
        res_mu  = res_obs.mean(axis=0)
        res_sd  = res_obs.std(axis=0) + 1e-8

        residual_z = ((residual - res_mu) / res_sd).astype(np.float32)
        residual_z[mask] = 0.0  # zero out masked entries

        # ── Session conditioning for inference ───────────────────────────
        # Use session-level mu/sigma from observed data
        sess_mu_t = torch.from_numpy(
            obs_mu.astype(np.float32)
        ).unsqueeze(0).to(device)       # (1, 96)
        sess_sigma_t = torch.from_numpy(
            obs_sigma.astype(np.float32)
        ).unsqueeze(0).to(device)       # (1, 96)

        # ── Find masked blocks ──────────────────────────────────────────────
        blocks = find_masked_blocks(mask)
        if len(blocks) == 0:
            return sbp_m.copy()

        pred_sum   = np.zeros((N, C), dtype=np.float64)
        pred_count = np.zeros((N, C), dtype=np.float64)

        model.eval()
        kin_f32 = kin.astype(np.float32)

        with torch.no_grad():
            for b_start, b_end in blocks:
                win_start = max(0, b_start - context_margin)
                win_end   = min(N, b_end + context_margin)
                total_len = win_end - win_start

                if total_len <= max_window:
                    windows = [(win_start, win_end)]
                else:
                    step = max_window - context_margin
                    windows = []
                    for ws in range(win_start, win_end, step):
                        we = min(ws + max_window, N)
                        if we - ws >= 32:
                            windows.append((ws, we))

                for ws, we in windows:
                    wlen = we - ws

                    s_win = residual_z[ws:we]
                    m_win = mask[ws:we]
                    k_win = kin_f32[ws:we]

                    s_t  = torch.from_numpy(s_win).unsqueeze(0).to(device)
                    m_t  = torch.from_numpy(m_win).unsqueeze(0).to(device)
                    k_t  = torch.from_numpy(k_win).unsqueeze(0).to(device)
                    pm_t = torch.zeros(1, wlen, dtype=torch.bool, device=device)

                    out = model(s_t, m_t, k_t, pm_t,
                                session_mu=sess_mu_t,
                                session_sigma=sess_sigma_t
                                ).squeeze(0).cpu().numpy()

                    # Accumulate predictions at masked positions
                    for i in range(wlen):
                        t_global = ws + i
                        if t_global < N and mask[t_global].any():
                            m = mask[t_global]
                            pred_sum[t_global, m]   += out[i, m]
                            pred_count[t_global, m] += 1.0

        # ── Reconstruct: un-z-score → add drift ────────────────────────────
        result = sbp_m.copy()  # start from original (observed entries preserved)

        has_pred = pred_count > 0
        if has_pred.any():
            # Average overlapping predictions, un-z-score, add drift
            avg_z = pred_sum[has_pred] / pred_count[has_pred]
            # Broadcast res_sd and res_mu: (96,) -> (N, 96) via tile
            sd_full = np.broadcast_to(res_sd, (N, C))
            mu_full = np.broadcast_to(res_mu, (N, C))
            result[has_pred] = avg_z * sd_full[has_pred] \
                             + mu_full[has_pred] \
                             + drift[has_pred]

        # ── Fallback for any still-missing entries ──────────────────────────
        still_missing = mask & (pred_count == 0)
        if still_missing.any():
            ch_means = sbp_m[unmasked_bins].mean(axis=0)
            for ch in range(C):
                result[still_missing[:, ch], ch] = ch_means[ch]

        return result


    # =========================================================================
    # 7)  Evaluation & Submission
    # =========================================================================

    def eval_nmse(pred, true, mask):
        """Compute NMSE matching the competition metric."""
        t_idx, c_idx = np.where(mask)
        var_ch = true.var(axis=0)
        errs = (pred[t_idx, c_idx] - true[t_idx, c_idx]) ** 2
        ch_groups = defaultdict(list)
        for i in range(len(t_idx)):
            ch_groups[c_idx[i]].append(errs[i])
        return np.mean([
            np.mean(v) / (var_ch[c] + 1e-12)
            for c, v in ch_groups.items()
        ])

    def make_synthetic_test(sbp, kin, starts, ends, seed=42,
                            n_holdout=10, n_mask_ch=30):
        """Create synthetic test masking from a training session."""
        rng = np.random.default_rng(seed)
        holdout_ids = rng.choice(len(starts), n_holdout, replace=False)
        N = sbp.shape[0]
        mask = np.zeros((N, 96), dtype=bool)
        for tid in holdout_ids:
            s, e = starts[tid], ends[tid]
            for t in range(s, e):
                mask[t, rng.choice(96, n_mask_ch, replace=False)] = True
        sbp_masked = sbp.copy()
        sbp_masked[mask] = 0.0
        return sbp_masked, mask


    def evaluate_with_drift(data_root, model, session_ids, device="cpu",
                            max_window=512, verbose=True):
        """
        Evaluate using the full drift-aware pipeline on synthetic test data.

        For training sessions, we:
        1. Create synthetic masking
        2. Use the pre-computed drift from prepare_data.py
        3. Run the full inference pipeline
        4. Score against ground truth
        """
        prepared = data_root / "prepared"
        scores = []

        for sid in session_ids:
            try:
                sbp, kin, starts, ends = load_train_session(data_root, sid)
            except FileNotFoundError:
                if verbose:
                    print(f"  {sid}: SKIP (not found)")
                continue

            sbp_masked, mask = make_synthetic_test(sbp, kin, starts, ends, seed=42)
            N, C = sbp.shape

            # Load cached drift
            drift_path = prepared / "drift" / f"{sid}_drift.npy"
            stats_path = prepared / "drift" / f"{sid}_stats.npz"

            if drift_path.exists():
                drift = np.load(drift_path).astype(np.float64)
                stats = np.load(stats_path)
            else:
                if verbose:
                    print(f"  {sid}: no cached drift, skipping")
                continue

            # Compute residual and z-score from observed bins
            residual = sbp_masked - drift
            unmasked_bins = ~mask.any(axis=1)
            res_obs = residual[unmasked_bins]
            res_mu = res_obs.mean(axis=0)
            res_sd = res_obs.std(axis=0) + 1e-8

            residual_z = ((residual - res_mu) / res_sd).astype(np.float32)
            residual_z[mask] = 0.0

            blocks = find_masked_blocks(mask)
            pred_sum   = np.zeros((N, C), dtype=np.float64)
            pred_count = np.zeros((N, C), dtype=np.float64)
            kin_f32 = kin.astype(np.float32)

            # Session conditioning from observed data
            obs_mu = sbp[unmasked_bins].mean(axis=0).astype(np.float32)
            obs_sigma = (sbp[unmasked_bins].std(axis=0) + 1e-8).astype(np.float32)
            sess_mu_t = torch.from_numpy(obs_mu).unsqueeze(0).to(device)
            sess_sigma_t = torch.from_numpy(obs_sigma).unsqueeze(0).to(device)

            model.eval()
            with torch.no_grad():
                for b_start, b_end in blocks:
                    win_start = max(0, b_start - 64)
                    win_end   = min(N, b_end + 64)
                    total_len = win_end - win_start

                    if total_len <= max_window:
                        windows = [(win_start, win_end)]
                    else:
                        step = max_window - 64
                        windows = []
                        for ws in range(win_start, win_end, step):
                            we = min(ws + max_window, N)
                            if we - ws >= 32:
                                windows.append((ws, we))

                    for ws, we in windows:
                        wlen = we - ws
                        s_t  = torch.from_numpy(residual_z[ws:we]).unsqueeze(0).to(device)
                        m_t  = torch.from_numpy(mask[ws:we]).unsqueeze(0).to(device)
                        k_t  = torch.from_numpy(kin_f32[ws:we]).unsqueeze(0).to(device)
                        pm_t = torch.zeros(1, wlen, dtype=torch.bool, device=device)

                        out = model(s_t, m_t, k_t, pm_t,
                                    session_mu=sess_mu_t,
                                    session_sigma=sess_sigma_t
                                    ).squeeze(0).cpu().numpy()

                        for i in range(wlen):
                            t_g = ws + i
                            if t_g < N and mask[t_g].any():
                                m = mask[t_g]
                                pred_sum[t_g, m]   += out[i, m]
                                pred_count[t_g, m] += 1.0

            # Reconstruct: un-z-score → add drift (vectorised)
            result = sbp_masked.copy()
            has_pred = pred_count > 0
            if has_pred.any():
                avg_z = pred_sum[has_pred] / pred_count[has_pred]
                sd_full = np.broadcast_to(res_sd, (N, C))
                mu_full = np.broadcast_to(res_mu, (N, C))
                result[has_pred] = avg_z * sd_full[has_pred] \
                                 + mu_full[has_pred] \
                                 + drift[has_pred]

            # Fallback
            still_missing = mask & (pred_count == 0)
            if still_missing.any():
                ch_means = sbp[unmasked_bins].mean(axis=0)
                for ch in range(C):
                    result[still_missing[:, ch], ch] = ch_means[ch]

            nmse = eval_nmse(result, sbp, mask)
            scores.append(nmse)
            if verbose:
                print(f"  {sid}: NMSE={nmse:.4f}")

        if scores:
            print(f"\n  Mean NMSE: {np.mean(scores):.4f} ± {np.std(scores):.4f}")
        return scores


    def build_submission(data_root, model, out_csv, device="cpu",
                         max_window=512):
        """Generate submission CSV using drift-aware inference."""
        meta = pd.read_csv(data_root / "metadata.csv")
        test_ids = meta.loc[meta["split"] == "test", "session_id"].tolist()
        test_mask_df = pd.read_csv(data_root / "test_mask.csv")
        sub = pd.read_csv(data_root / "sample_submission.csv")
        preds = np.zeros(len(sub), dtype=np.float32)

        for sid in test_ids:
            rows = np.where(test_mask_df["session_id"].values == sid)[0]
            if len(rows) == 0:
                continue

            pred = predict_session(model, data_root, sid,
                                   device=device, max_window=max_window)

            tb = test_mask_df.loc[rows, "time_bin"].values.astype(int)
            ch = test_mask_df.loc[rows, "channel"].values.astype(int)
            preds[rows] = pred[tb, ch].astype(np.float32)
            print(f"  [OK] {sid}: {len(rows)} entries")

        sub["predicted_sbp"] = preds
        sub.to_csv(out_csv, index=False)
        print(f"  [DONE] Wrote {out_csv}")


    # =========================================================================
    # 8)  CLI
    # =========================================================================

def main():
    ap = argparse.ArgumentParser(description="Session-Conditioned MAE v4")
    ap.add_argument("--data_root", type=str, default="./data")
    ap.add_argument("--mode", choices=["train", "eval", "submit", "full"],
                    required=True)
    ap.add_argument("--split", type=str, default="difficulty_aware",
                    help="Split name from prepared/splits.json")

    # Model (v4 defaults: smaller, more regularised)
    ap.add_argument("--d_model", type=int, default=256)
    ap.add_argument("--n_heads", type=int, default=8)
    ap.add_argument("--n_layers", type=int, default=6)
    ap.add_argument("--d_ff", type=int, default=1024)
    ap.add_argument("--d_ch", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--stochastic_depth", type=float, default=0)

    # Data
    ap.add_argument("--max_window", type=int, default=512)
    ap.add_argument("--obs_weight", type=float, default=0.1)

    # Training
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--warmup_epochs", type=int, default=8)

    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--checkpoint", type=str, default="mae_v4_diff.pt")
    ap.add_argument("--out_csv", type=str, default="submission.csv")
    ap.add_argument("--n_eval_sessions", type=int, default=100)

    args = ap.parse_args()
    data_root = Path(args.data_root)

    if not HAS_TORCH:
        print("ERROR: PyTorch required")
        return

    meta = pd.read_csv(data_root / "metadata.csv")
    train_ids = meta.loc[meta["split"] == "train", "session_id"].tolist()

    if args.mode in ("train", "full"):
        model = train_mae_v4(
            data_root, split_name=args.split,
            d_model=args.d_model, n_heads=args.n_heads,
            n_layers=args.n_layers, d_ff=args.d_ff,
            d_ch=args.d_ch, dropout=args.dropout,
            stochastic_depth=args.stochastic_depth,
            max_window=args.max_window,
            batch_size=args.batch_size, lr=args.lr,
            weight_decay=args.weight_decay,
            epochs=args.epochs, warmup_epochs=args.warmup_epochs,
            obs_weight=args.obs_weight,
            device=args.device, checkpoint_path=args.checkpoint,
        )

        if args.mode == "full":
            rng = np.random.default_rng(99)
            n_eval = min(args.n_eval_sessions, len(train_ids))
            eval_ids = list(rng.choice(train_ids, size=n_eval, replace=False))
            print(f"\nEvaluating on {len(eval_ids)} sessions (drift-aware)...")
            evaluate_with_drift(data_root, model, eval_ids,
                                device=args.device, max_window=args.max_window)

            print("\nGenerating submission...")
            build_submission(data_root, model, Path(args.out_csv),
                             device=args.device, max_window=args.max_window)

    elif args.mode == "eval":
        model, ckpt = load_mae_v4(args.checkpoint, device=args.device)
        rng = np.random.default_rng(99)
        n_eval = min(args.n_eval_sessions, len(train_ids))
        eval_ids = list(rng.choice(train_ids, size=n_eval, replace=False))
        evaluate_with_drift(data_root, model, eval_ids,
                            device=args.device,
                            max_window=ckpt.get("max_window", args.max_window))

    elif args.mode == "submit":
        model, ckpt = load_mae_v4(args.checkpoint, device=args.device)
        build_submission(data_root, model, Path(args.out_csv),
                         device=args.device,
                         max_window=ckpt.get("max_window", args.max_window))


if __name__ == "__main__":
    main()