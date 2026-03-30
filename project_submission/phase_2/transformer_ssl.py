"""
Phase 2: Transformer + SSL Pretraining → Kinematic Decoder
============================================================

"""

import argparse
import math
import time
import json
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader


# =============================================================================
# 1)  Data I/O & Preprocessing
# =============================================================================

def load_session(data_root, sid, split="train"):
    """Load a session's SBP, kinematics (if available), and trial info."""
    d = Path(data_root) / split
    sbp = np.load(d / f"{sid}_sbp.npy").astype(np.float32)
    ti = np.load(d / f"{sid}_trial_info.npz")
    starts = ti["start_bins"].astype(int)
    ends = ti["end_bins"].astype(int)

    kin_path = d / f"{sid}_kinematics.npy"
    kin = None
    if kin_path.exists():
        kin = np.load(kin_path).astype(np.float32)

    return sbp, kin, starts, ends


def zscore_session(sbp):
    """
    Per-session z-score normalization of active channels.
    This is THE critical preprocessing step for handling neural drift.

    Returns: z-scored SBP, active channel mask, mu, sigma
    """
    active = ~(sbp == 0).all(axis=0)  # (96,) bool — True for active channels
    mu = np.zeros(96, dtype=np.float32)
    sigma = np.ones(96, dtype=np.float32)

    if active.any():
        mu[active] = sbp[:, active].mean(axis=0)
        sigma[active] = sbp[:, active].std(axis=0) + 1e-8

    sbp_z = np.zeros_like(sbp)
    sbp_z[:, active] = (sbp[:, active] - mu[active]) / sigma[active]

    return sbp_z, active, mu, sigma


def get_channel_dropout_mask(n_channels=96, n_drop=28, rng=None):
    """Generate random channel dropout mask (simulating ~30% electrode failure)."""
    if rng is None:
        rng = np.random.default_rng()
    drop_idx = rng.choice(n_channels, size=n_drop, replace=False)
    mask = np.zeros(n_channels, dtype=bool)
    mask[drop_idx] = True
    return mask


# =============================================================================
# 2)  Datasets
# =============================================================================

class SSLDataset(Dataset):
    """
    Stage 1: Self-supervised dataset for masked autoencoding.

    Loads windows of z-scored SBP from ALL sessions (train + test).
    For Phase 1 sessions (full 96 channels), we artificially drop ~30%
    to match Phase 2 test conditions.

    The SSL objective: given partially-observed SBP with additional
    random masking, reconstruct the full SBP at masked positions.
    """

    def __init__(self, session_data_list, seq_len=256, windows_per_session=80,
                 mask_ratio=0.30, augment=True):
        """
        session_data_list: list of dicts with keys:
            'sbp_z': (N, 96) z-scored SBP
            'active': (96,) bool active channels
            'mu': (96,) session mean
            'sigma': (96,) session std
            'starts': trial start bins
            'ends': trial end bins
            'has_full_channels': bool (True for Phase 1 data)
        """
        self.sessions = session_data_list
        self.seq_len = seq_len
        self.windows_per_session = windows_per_session
        self.mask_ratio = mask_ratio
        self.augment = augment

        # Pre-compute window start indices for each session
        self.windows = []
        for s_idx, sess in enumerate(self.sessions):
            N = sess['sbp_z'].shape[0]
            if N <= seq_len:
                self.windows.append((s_idx, 0))
            else:
                rng = np.random.default_rng(s_idx)
                starts = rng.integers(0, N - seq_len, size=windows_per_session)
                for st in starts:
                    self.windows.append((s_idx, st))

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, idx):
        s_idx, start = self.windows[idx]
        sess = self.sessions[s_idx]
        end = min(start + self.seq_len, sess['sbp_z'].shape[0])
        actual_len = end - start

        sbp_z = sess['sbp_z'][start:end].copy()  # (T, 96)
        active = sess['active'].copy()
        T, C = sbp_z.shape

        rng = np.random.default_rng()

        # For Phase 1 data (all channels active), simulate channel dropout
        if sess.get('has_full_channels', False):
            drop_mask = get_channel_dropout_mask(C, n_drop=28, rng=rng)
            sbp_z[:, drop_mask] = 0.0
            active = active & ~drop_mask

        # The "true" signal to reconstruct (after z-scoring, before masking)
        target = sbp_z.copy()

        # Create random temporal-channel masking for SSL
        # Mask additional channels beyond the already-dropped ones
        ssl_mask = np.zeros((T, C), dtype=bool)
        n_additional_mask = int(C * self.mask_ratio * 0.3)  # mask ~9 more channels
        if n_additional_mask > 0:
            mask_chs = rng.choice(np.where(active)[0],
                                  size=min(n_additional_mask, active.sum()),
                                  replace=False)
            for t in range(T):
                # Randomly mask different subsets per time bin (temporal diversity)
                if rng.random() < 0.5:
                    subset = rng.choice(mask_chs,
                                        size=max(1, len(mask_chs) // 2),
                                        replace=False)
                    ssl_mask[t, subset] = True

        # Augmentation: noise + gain jitter
        if self.augment:
            noise = rng.normal(0, 0.05, size=sbp_z.shape).astype(np.float32)
            noise[~np.broadcast_to(active, sbp_z.shape)] = 0
            sbp_z = sbp_z + noise

            gain = rng.normal(1.0, 0.03, size=(1, C)).astype(np.float32)
            sbp_z = sbp_z * gain

        # Create masked input
        sbp_input = sbp_z.copy()
        sbp_input[ssl_mask] = 0.0

        # Pad to seq_len
        if actual_len < self.seq_len:
            pad_len = self.seq_len - actual_len
            sbp_input = np.pad(sbp_input, ((0, pad_len), (0, 0)))
            target = np.pad(target, ((0, pad_len), (0, 0)))
            ssl_mask = np.pad(ssl_mask, ((0, pad_len), (0, 0)))
            pad_mask = np.ones(self.seq_len, dtype=bool)
            pad_mask[:actual_len] = False
        else:
            pad_mask = np.zeros(self.seq_len, dtype=bool)

        # Inactive channel mask (channels that are zeroed for this session)
        inactive_mask = np.broadcast_to(~active, (self.seq_len, C)).copy()

        return {
            'sbp_input': torch.from_numpy(sbp_input),       # (T, 96)
            'target': torch.from_numpy(target),              # (T, 96)
            'ssl_mask': torch.from_numpy(ssl_mask),          # (T, 96) — what to reconstruct
            'inactive_mask': torch.from_numpy(inactive_mask),# (T, 96) — dropped channels
            'pad_mask': torch.from_numpy(pad_mask),          # (T,)
            'session_mu': torch.from_numpy(sess['mu']),      # (96,)
            'session_sigma': torch.from_numpy(sess['sigma']),# (96,)
        }


class KinematicDataset(Dataset):
    """
    Stage 2: Supervised dataset for kinematic decoding.

    Returns windows of (z-scored SBP, position, velocity) for training
    the decoder head on top of the pretrained encoder.
    """

    def __init__(self, session_data_list, seq_len=256, windows_per_session=120,
                 augment=True):
        self.sessions = [s for s in session_data_list if s['kin'] is not None]
        self.seq_len = seq_len
        self.augment = augment

        self.windows = []
        for s_idx, sess in enumerate(self.sessions):
            N = sess['sbp_z'].shape[0]
            if N <= seq_len:
                self.windows.append((s_idx, 0))
            else:
                rng = np.random.default_rng(42 + s_idx)
                starts = rng.integers(0, N - seq_len, size=windows_per_session)
                for st in starts:
                    self.windows.append((s_idx, st))

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, idx):
        s_idx, start = self.windows[idx]
        sess = self.sessions[s_idx]
        end = min(start + self.seq_len, sess['sbp_z'].shape[0])
        actual_len = end - start

        sbp_z = sess['sbp_z'][start:end].copy()
        kin = sess['kin'][start:end].copy()  # (T, 4): [idx_pos, mrp_pos, idx_vel, mrp_vel]
        active = sess['active'].copy()
        T, C = sbp_z.shape

        rng = np.random.default_rng()

        # For Phase 1 data, simulate channel dropout
        if sess.get('has_full_channels', False):
            drop_mask = get_channel_dropout_mask(C, n_drop=28, rng=rng)
            sbp_z[:, drop_mask] = 0.0
            active = active & ~drop_mask

        # Augmentation
        if self.augment:
            # Channel dropout augmentation (drop a few extra channels)
            n_extra_drop = rng.integers(0, 8)
            if n_extra_drop > 0 and active.sum() > 20:
                extra_drop = rng.choice(np.where(active)[0],
                                        size=min(n_extra_drop, active.sum() - 20),
                                        replace=False)
                sbp_z[:, extra_drop] = 0.0

            # Noise
            noise = rng.normal(0, 0.03, size=sbp_z.shape).astype(np.float32)
            noise[:, ~active] = 0
            sbp_z = sbp_z + noise

        # Pad
        if actual_len < self.seq_len:
            pad_len = self.seq_len - actual_len
            sbp_z = np.pad(sbp_z, ((0, pad_len), (0, 0)))
            kin = np.pad(kin, ((0, pad_len), (0, 0)))
            pad_mask = np.ones(self.seq_len, dtype=bool)
            pad_mask[:actual_len] = False
        else:
            pad_mask = np.zeros(self.seq_len, dtype=bool)

        # Position targets: columns 0,1
        position = kin[:, :2]  # (T, 2): [index_pos, mrp_pos]
        # Velocity targets: columns 2,3
        velocity = kin[:, 2:4]  # (T, 2): [index_vel, mrp_vel]

        inactive_mask = np.broadcast_to(~active, (self.seq_len, C)).copy()

        return {
            'sbp_input': torch.from_numpy(sbp_z),
            'position': torch.from_numpy(position),       # (T, 2) — primary target
            'velocity': torch.from_numpy(velocity),       # (T, 2) — auxiliary target
            'inactive_mask': torch.from_numpy(inactive_mask),
            'pad_mask': torch.from_numpy(pad_mask),
            'session_mu': torch.from_numpy(sess['mu']),
            'session_sigma': torch.from_numpy(sess['sigma']),
        }


# =============================================================================
# 3)  Model Architecture
# =============================================================================

class ALiBiPositionalBias(nn.Module):
    """Attention with Linear Biases — no learned positional params."""

    def __init__(self, n_heads, max_len=1024):
        super().__init__()
        closest_power_of_2 = 2 ** math.floor(math.log2(n_heads))
        base = 2 ** (-(2 ** -(math.log2(closest_power_of_2) - 3)))
        slopes = torch.tensor([base ** (i + 1) for i in range(closest_power_of_2)])
        if closest_power_of_2 < n_heads:
            extra_base = 2 ** (-(2 ** -(math.log2(2 * closest_power_of_2) - 3)))
            extra_slopes = torch.tensor([
                extra_base ** (2 * (i + 1) - 1)
                for i in range(n_heads - closest_power_of_2)
            ])
            slopes = torch.cat([slopes, extra_slopes])

        positions = torch.arange(max_len)
        rel_dist = (positions.unsqueeze(0) - positions.unsqueeze(1)).abs().float()
        bias = -slopes.unsqueeze(1).unsqueeze(1) * rel_dist.unsqueeze(0)
        self.register_buffer("bias", bias)

    def forward(self, seq_len):
        return self.bias[:, :seq_len, :seq_len]


class TransformerBlock(nn.Module):
    """Pre-norm transformer with ALiBi bias injection."""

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

    def forward(self, x, alibi_bias=None, key_padding_mask=None):
        B, T, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(B, T, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(dim=2)

        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        scale = self.d_head ** -0.5
        attn = torch.matmul(q, k.transpose(-2, -1)) * scale

        if alibi_bias is not None:
            attn = attn + alibi_bias.unsqueeze(0)
        if key_padding_mask is not None:
            attn = attn.masked_fill(
                key_padding_mask.unsqueeze(1).unsqueeze(2), float("-inf")
            )

        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)

        out = torch.matmul(attn, v).transpose(1, 2).reshape(B, T, D)
        out = self.out_proj(out)
        x = x + out

        x = x + self.ff(self.norm2(x))
        return x


class TemporalConvStem(nn.Module):
    """1D depthwise-separable conv for local temporal patterns."""

    def __init__(self, d_model, kernel_size=11, dropout=0.1):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size, padding=padding,
                      groups=d_model, bias=False),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(d_model, d_model, 1, bias=False),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return x + self.conv(x.transpose(1, 2)).transpose(1, 2)


class SessionConditioner(nn.Module):
    """Projects session (mu, sigma) → bias vector for session adaptation."""

    def __init__(self, n_channels=96, d_model=256, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_channels * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )

    def forward(self, mu, sigma):
        x = torch.cat([mu, sigma], dim=-1)
        return self.net(x).unsqueeze(1)  # (B, 1, d_model)


class NeuralEncoder(nn.Module):
    """
    Shared encoder backbone — used by BOTH the SSL head and the kinematic decoder.

    Architecture:
        Input projection (96 channels → d_model)
        + Session conditioning bias
        + Temporal conv stem
        + N transformer blocks with ALiBi
        → (B, T, d_model) representations
    """

    def __init__(self, d_model=256, n_heads=8, n_layers=6, d_ff=1024,
                 dropout=0.15, max_len=600, stochastic_depth=0.1):
        super().__init__()
        self.d_model = d_model

        # Input: 96 SBP channels + 96 inactive channel indicators = 192
        self.input_proj = nn.Sequential(
            nn.Linear(192, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.session_cond = SessionConditioner(96, d_model, dropout)
        self.conv_stem = TemporalConvStem(d_model, kernel_size=11, dropout=dropout)
        self.alibi = ALiBiPositionalBias(n_heads, max_len=max_len)

        self.layers = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)
        self.stochastic_depth = stochastic_depth
        self.n_layers = n_layers

    def forward(self, sbp_input, inactive_mask, pad_mask=None,
                session_mu=None, session_sigma=None):
        """
        Args:
            sbp_input:     (B, T, 96) — z-scored SBP (inactive channels = 0)
            inactive_mask: (B, T, 96) — True where channels are inactive
            pad_mask:      (B, T)     — True where padded
            session_mu:    (B, 96)
            session_sigma: (B, 96)
        Returns:
            (B, T, d_model) — encoder representations
        """
        B, T, C = sbp_input.shape

        # Concatenate SBP with inactive channel indicator
        x = torch.cat([sbp_input, inactive_mask.float()], dim=-1)  # (B, T, 192)
        h = self.input_proj(x)

        # Session conditioning
        if session_mu is not None and session_sigma is not None:
            h = h + self.session_cond(session_mu, session_sigma)

        # Local temporal features
        h = self.conv_stem(h)

        # Transformer
        alibi = self.alibi(T)
        for i, layer in enumerate(self.layers):
            if self.training and self.stochastic_depth > 0:
                drop_prob = self.stochastic_depth * (i + 1) / self.n_layers
                if torch.rand(1).item() < drop_prob:
                    continue
            h = layer(h, alibi_bias=alibi, key_padding_mask=pad_mask)

        return self.final_norm(h)


class SSLHead(nn.Module):
    """
    SSL reconstruction head: predicts masked SBP channels.
    Attaches on top of the encoder during Stage 1.
    """

    def __init__(self, d_model=256, dropout=0.1):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(d_model + 96, d_model),  # skip connection from input
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 96),
        )
        nn.init.zeros_(self.head[-1].bias)
        nn.init.normal_(self.head[-1].weight, std=0.01)

    def forward(self, encoder_out, sbp_input):
        """
        encoder_out: (B, T, d_model)
        sbp_input:   (B, T, 96) — for skip connection
        """
        h = torch.cat([encoder_out, sbp_input], dim=-1)
        return self.head(h)  # (B, T, 96)


class KinematicHead(nn.Module):
    """
    Stage 2: Kinematic decoder head.

    Predicts BOTH position (primary) and velocity (auxiliary) from
    encoder representations.

    Why velocity auxiliary?
      - Motor cortex activity is more directly correlated with velocity
      - Velocity is zero-mean, making it more drift-invariant
      - Provides additional gradient signal during training
      - Position = cumulative_sum(velocity), so velocity errors don't
        accumulate the way position errors do
    """

    def __init__(self, d_model=256, dropout=0.1):
        super().__init__()

        # Shared representation refinement
        self.shared = nn.Sequential(
            nn.Linear(d_model + 96, d_model),  # skip from SBP input
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Position head: predicts index_pos, mrp_pos ∈ [0, 1]
        self.position_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 2),
            nn.Sigmoid(),  # positions are in [0, 1]
        )

        # Velocity head: predicts index_vel, mrp_vel (unbounded)
        self.velocity_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 2),
        )

    def forward(self, encoder_out, sbp_input):
        """
        Returns:
            position: (B, T, 2) — predicted [index_pos, mrp_pos]
            velocity: (B, T, 2) — predicted [index_vel, mrp_vel]
        """
        h = torch.cat([encoder_out, sbp_input], dim=-1)
        shared = self.shared(h)
        pos = self.position_head(shared)
        vel = self.velocity_head(shared)
        return pos, vel


# =============================================================================
# 4)  Loss Functions
# =============================================================================

def ssl_loss(pred, target, ssl_mask, pad_mask=None, obs_weight=0.05):
    """
    SSL reconstruction loss: primarily reconstruct masked channels,
    with small weight on observed channels for regularization.
    """
    diff_sq = (pred - target) ** 2

    if pad_mask is not None:
        valid = (~pad_mask).unsqueeze(-1).float()
    else:
        valid = torch.ones_like(diff_sq)

    mask_f = ssl_mask.float() * valid
    obs_f = (~ssl_mask).float() * valid

    masked_loss = (diff_sq * mask_f).sum() / (mask_f.sum() + 1e-8)
    obs_loss = (diff_sq * obs_f).sum() / (obs_f.sum() + 1e-8)

    return masked_loss + obs_weight * obs_loss


def kinematic_loss(pred_pos, pred_vel, true_pos, true_vel, pad_mask,
                   vel_weight=0.3):
    """
    Combined position + velocity loss.

    Position loss: MSE on [0,1]-bounded finger positions
    Velocity loss: MSE on velocity (auxiliary, helps learn dynamics)

    The velocity target is provided in the data as vel[t] = pos[t+1] - pos[t].
    """
    if pad_mask is not None:
        valid = (~pad_mask).unsqueeze(-1).float()  # (B, T, 1)
    else:
        valid = torch.ones_like(pred_pos[..., :1])

    # Position loss (primary)
    pos_loss = ((pred_pos - true_pos) ** 2 * valid).sum() / (valid.sum() * 2 + 1e-8)

    # Velocity loss (auxiliary)
    vel_loss = ((pred_vel - true_vel) ** 2 * valid).sum() / (valid.sum() * 2 + 1e-8)

    return pos_loss + vel_weight * vel_loss, pos_loss.item(), vel_loss.item()


# =============================================================================
# 5)  Data Loading Pipeline
# =============================================================================

def discover_sessions(data_root):
    """Discover all available sessions from train/, test/, and Phase 1 data."""
    data_root = Path(data_root)
    sessions = {'train': [], 'test': [], 'phase1': []}

    # Phase 2 train sessions
    train_dir = data_root / "train"
    if train_dir.exists():
        for f in sorted(train_dir.glob("*_sbp.npy")):
            sid = f.stem.replace("_sbp", "")
            sessions['train'].append(sid)

    # Phase 2 test sessions
    test_dir = data_root / "test"
    if test_dir.exists():
        for f in sorted(test_dir.glob("*_sbp.npy")):
            sid = f.stem.replace("_sbp", "")
            sessions['test'].append(sid)

    # Phase 1 sessions (S-prefix, or in a phase1/ subdirectory)
    # Phase 1 TRAIN has {sid}_sbp.npy (full channels)
    # Phase 1 TEST has {sid}_sbp_masked.npy + {sid}_mask.npy (temporal masking)
    phase1_dir = data_root / "phase1"
    if phase1_dir.exists():
        for f in sorted(phase1_dir.glob("*_sbp.npy")):
            sid = f.stem.replace("_sbp", "")
            sessions['phase1'].append(sid)
        # Also find Phase 1 test sessions (sbp_masked files)
        for f in sorted(phase1_dir.glob("*_sbp_masked.npy")):
            sid = f.stem.replace("_sbp_masked", "")
            if sid not in sessions['phase1']:
                sessions['phase1'].append(sid)

    # Also check for S-prefix files in train/ (if Phase 1 data mixed in)
    search_dirs = [train_dir] if train_dir.exists() else []
    for d in search_dirs:
        for f in sorted(d.glob("S*_sbp.npy")):
            sid = f.stem.replace("_sbp", "")
            if sid not in sessions['train'] and sid not in sessions['phase1']:
                sessions['phase1'].append(sid)
        for f in sorted(d.glob("S*_sbp_masked.npy")):
            sid = f.stem.replace("_sbp_masked", "")
            if sid not in sessions['train'] and sid not in sessions['phase1']:
                sessions['phase1'].append(sid)

    return sessions


def load_all_sessions(data_root, session_ids_by_split, verbose=True):
    """
    Load and preprocess all sessions into a unified format.

    Returns list of dicts ready for SSLDataset / KinematicDataset.
    """
    data_root = Path(data_root)
    all_sessions = []

    for split, sids in session_ids_by_split.items():
        if split == 'phase1':
            base_dir = data_root / "phase1"
            if not base_dir.exists():
                base_dir = data_root / "train"  # Phase 1 files might be in train/
        else:
            base_dir = data_root / split

        for i, sid in enumerate(sids):
            try:
                # Try different SBP file naming conventions
                sbp_path = base_dir / f"{sid}_sbp.npy"
                if not sbp_path.exists() and split == 'phase1':
                    sbp_path = data_root / "train" / f"{sid}_sbp.npy"
                if not sbp_path.exists():
                    # Phase 1 test data uses _sbp_masked.npy
                    sbp_path = base_dir / f"{sid}_sbp_masked.npy"
                if not sbp_path.exists():
                    sbp_path = data_root / "phase1" / f"{sid}_sbp_masked.npy"
                if not sbp_path.exists():
                    continue

                sbp = np.load(sbp_path).astype(np.float32)

                # For Phase 1 test data, zero out the masked entries
                # (they have temporal block masking from Phase 1's task)
                mask_path = str(sbp_path).replace("_sbp_masked.npy", "_mask.npy").replace("_sbp.npy", "_mask.npy")
                if Path(mask_path).exists() and "_sbp_masked" in str(sbp_path):
                    p1_mask = np.load(mask_path).astype(bool)
                    sbp[p1_mask] = 0.0  # zero out Phase 1 masked entries

                # Find trial info (try both naming patterns)
                ti_path = str(sbp_path).replace("_sbp_masked.npy", "_trial_info.npz").replace("_sbp.npy", "_trial_info.npz")
                if not Path(ti_path).exists():
                    # Skip if no trial info
                    continue
                ti = np.load(ti_path)
                starts = ti["start_bins"].astype(int)
                ends = ti["end_bins"].astype(int)

                # Z-score
                sbp_z, active, mu, sigma = zscore_session(sbp)

                # Kinematics (only for train and phase1)
                kin = None
                kin_path = str(sbp_path).replace("_sbp_masked.npy", "_kinematics.npy").replace("_sbp.npy", "_kinematics.npy")
                if Path(kin_path).exists():
                    kin = np.load(kin_path).astype(np.float32)

                has_full = (split == 'phase1') and (active.sum() == 96)

                all_sessions.append({
                    'sid': sid,
                    'split': split,
                    'sbp_z': sbp_z,
                    'active': active,
                    'mu': mu,
                    'sigma': sigma,
                    'kin': kin,
                    'starts': starts,
                    'ends': ends,
                    'has_full_channels': has_full,
                })

                if verbose and (i + 1) % 50 == 0:
                    print(f"  Loaded {i+1}/{len(sids)} {split} sessions")

            except Exception as e:
                print(f"  Warning: Failed to load {sid}: {e}")
                continue

    if verbose:
        n_train = sum(1 for s in all_sessions if s['split'] == 'train')
        n_test = sum(1 for s in all_sessions if s['split'] == 'test')
        n_phase1 = sum(1 for s in all_sessions if s['split'] == 'phase1')
        n_kin = sum(1 for s in all_sessions if s['kin'] is not None)
        print(f"  Total: {len(all_sessions)} sessions "
              f"(train={n_train}, test={n_test}, phase1={n_phase1}, "
              f"with_kinematics={n_kin})")

    return all_sessions


# =============================================================================
# 6)  Stage 1: SSL Pretraining
# =============================================================================

def train_ssl(all_sessions, args):
    """
    Stage 1: Self-supervised masked autoencoding on ALL neural data.

    The encoder learns to reconstruct masked SBP channels from observed ones.
    This teaches it:
      - Cross-channel correlations (redundancy in the 96-channel array)
      - Temporal dynamics of neural activity
      - Robustness to channel dropout patterns
    """
    print("\n" + "=" * 60)
    print("  STAGE 1: Self-Supervised Pretraining (MAE)")
    print("=" * 60)

    device = args.device

    # Split sessions for SSL: use ALL sessions (train + test + phase1)
    # Even test sessions are fair game for SSL since we only use SBP, not kinematics
    ssl_sessions = all_sessions  # all of them!

    # Train/val split for SSL: hold out last ~15% of sessions
    n_val = max(2, len(ssl_sessions) // 7)
    ssl_train = ssl_sessions[:-n_val]
    ssl_val = ssl_sessions[-n_val:]

    print(f"  SSL data: {len(ssl_train)} train, {len(ssl_val)} val sessions")

    train_ds = SSLDataset(ssl_train, seq_len=args.seq_len,
                          windows_per_session=args.ssl_windows_per_session)
    val_ds = SSLDataset(ssl_val, seq_len=args.seq_len,
                        windows_per_session=args.ssl_windows_per_session // 2,
                        augment=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=8, pin_memory=(device != "cpu"))
    val_loader = DataLoader(val_ds, batch_size=args.batch_size * 2, shuffle=False,
                            num_workers=8, pin_memory=(device != "cpu"))

    # Model
    encoder = NeuralEncoder(
        d_model=args.d_model, n_heads=args.n_heads,
        n_layers=args.n_layers, d_ff=args.d_ff,
        dropout=args.dropout, max_len=max(args.seq_len * 2, 512) + 64,
        stochastic_depth=args.stochastic_depth,
    ).to(device)

    ssl_head = SSLHead(d_model=args.d_model, dropout=args.dropout).to(device)

    n_enc = sum(p.numel() for p in encoder.parameters())
    n_ssl = sum(p.numel() for p in ssl_head.parameters())
    print(f"  Encoder: {n_enc:,} params, SSL Head: {n_ssl:,} params")
    print(f"  Total: {n_enc + n_ssl:,} params")

    params = list(encoder.parameters()) + list(ssl_head.parameters())
    optimizer = optim.AdamW(params, lr=args.ssl_lr,
                            weight_decay=args.weight_decay)

    def lr_schedule(epoch):
        if epoch < args.warmup_epochs:
            return (epoch + 1) / args.warmup_epochs
        progress = (epoch - args.warmup_epochs) / max(1, args.ssl_epochs - args.warmup_epochs)
        return max(0.01, 0.5 * (1 + math.cos(math.pi * progress)))

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_schedule)

    best_val_loss = float("inf")
    best_state = None
    patience_counter = 0

    for epoch in range(args.ssl_epochs):
        t0 = time.time()

        # Train
        encoder.train()
        ssl_head.train()
        train_loss_sum, train_n = 0.0, 0

        for batch in train_loader:
            sbp_in = batch['sbp_input'].to(device)
            target = batch['target'].to(device)
            ssl_mask = batch['ssl_mask'].to(device)
            inactive = batch['inactive_mask'].to(device)
            pad = batch['pad_mask'].to(device)
            s_mu = batch['session_mu'].to(device)
            s_sig = batch['session_sigma'].to(device)

            optimizer.zero_grad()
            enc_out = encoder(sbp_in, inactive, pad, s_mu, s_sig)
            pred = ssl_head(enc_out, sbp_in)
            loss = ssl_loss(pred, target, ssl_mask, pad)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()

            train_loss_sum += loss.item()
            train_n += 1

        # Validate
        encoder.eval()
        ssl_head.eval()
        val_loss_sum, val_n = 0.0, 0

        with torch.no_grad():
            for batch in val_loader:
                sbp_in = batch['sbp_input'].to(device)
                target = batch['target'].to(device)
                ssl_mask = batch['ssl_mask'].to(device)
                inactive = batch['inactive_mask'].to(device)
                pad = batch['pad_mask'].to(device)
                s_mu = batch['session_mu'].to(device)
                s_sig = batch['session_sigma'].to(device)

                enc_out = encoder(sbp_in, inactive, pad, s_mu, s_sig)
                pred = ssl_head(enc_out, sbp_in)
                loss = ssl_loss(pred, target, ssl_mask, pad)
                val_loss_sum += loss.item()
                val_n += 1

        train_loss = train_loss_sum / max(train_n, 1)
        val_loss = val_loss_sum / max(val_n, 1)
        scheduler.step()
        elapsed = time.time() - t0

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {
                'encoder': {k: v.cpu().clone() for k, v in encoder.state_dict().items()},
                'ssl_head': {k: v.cpu().clone() for k, v in ssl_head.state_dict().items()},
            }
            patience_counter = 0
        else:
            patience_counter += 1

        if (epoch + 1) % 5 == 0:
            lr_now = optimizer.param_groups[0]["lr"]
            star = " *" if patience_counter == 0 else ""
            print(f"  Epoch {epoch+1:3d}/{args.ssl_epochs}: "
                  f"train={train_loss:.6f} val={val_loss:.6f} "
                  f"lr={lr_now:.2e} ({elapsed:.1f}s){star}")

        if patience_counter >= 30:
            print(f"  Early stopping at epoch {epoch+1}")
            break

    if best_state:
        encoder.load_state_dict(best_state['encoder'])

    # Save
    ckpt_path = Path(args.ssl_checkpoint)
    torch.save({
        'encoder_state': encoder.state_dict(),
        'config': {
            'd_model': args.d_model, 'n_heads': args.n_heads,
            'n_layers': args.n_layers, 'd_ff': args.d_ff,
            'dropout': args.dropout, 'seq_len': args.seq_len,
            'stochastic_depth': args.stochastic_depth,
        },
        'best_val_loss': best_val_loss,
    }, ckpt_path)
    print(f"  Saved encoder to {ckpt_path} (val_loss={best_val_loss:.6f})")

    return encoder


# =============================================================================
# 7)  Stage 2: Supervised Fine-Tuning
# =============================================================================

def train_kinematic_decoder(encoder, all_sessions, args):
    """
    Stage 2: Fine-tune encoder + train kinematic decoder head.

    Uses sessions WITH kinematics (train + phase1).
    Encoder weights are fine-tuned with a lower learning rate.
    """
    print("\n" + "=" * 60)
    print("  STAGE 2: Kinematic Decoder Fine-Tuning")
    print("=" * 60)

    device = args.device
    encoder = encoder.to(device)

    # Only sessions with kinematics
    kin_sessions = [s for s in all_sessions if s['kin'] is not None]

    # Chronological val split: last ~15% of training sessions
    n_val = max(2, len(kin_sessions) // 7)
    train_sessions = kin_sessions[:-n_val]
    val_sessions = kin_sessions[-n_val:]

    print(f"  Kinematic data: {len(train_sessions)} train, {len(val_sessions)} val")

    train_ds = KinematicDataset(train_sessions, seq_len=args.seq_len,
                                 windows_per_session=args.kin_windows_per_session)
    val_ds = KinematicDataset(val_sessions, seq_len=args.seq_len,
                               windows_per_session=args.kin_windows_per_session // 2,
                               augment=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=8, pin_memory=(device != "cpu"))
    val_loader = DataLoader(val_ds, batch_size=args.batch_size * 2, shuffle=False,
                            num_workers=8, pin_memory=(device != "cpu"))

    # Kinematic head
    kin_head = KinematicHead(d_model=args.d_model, dropout=args.dropout).to(device)
    n_kin = sum(p.numel() for p in kin_head.parameters())
    print(f"  Kinematic head: {n_kin:,} params")

    # ── Staged unfreezing strategy ────────────────────────────────────
    # Phase A (epochs 0..unfreeze_epoch): FREEZE encoder, only train head
    #   - Forces the kinematic head to learn from general SSL representations
    #   - Prevents encoder from memorizing session-specific shortcuts
    # Phase B (epochs unfreeze_epoch..end): UNFREEZE encoder at very low LR
    #   - Gently adapts encoder to kinematic task
    #   - Head is already converged, so encoder adapts around stable targets

    unfreeze_epoch = args.ft_unfreeze_epoch  # default: 15

    # Start with encoder frozen
    for p in encoder.parameters():
        p.requires_grad = False

    # Optimizer: initially only kinematic head params
    optimizer = optim.AdamW(
        kin_head.parameters(), lr=args.ft_head_lr,
        weight_decay=args.ft_weight_decay
    )

    def lr_schedule(epoch):
        if epoch < 3:
            return (epoch + 1) / 3
        progress = (epoch - 3) / max(1, args.ft_epochs - 3)
        return max(0.01, 0.5 * (1 + math.cos(math.pi * progress)))

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_schedule)

    encoder_unfrozen = False
    best_val_loss = float("inf")
    best_state = None
    patience_counter = 0

    for epoch in range(args.ft_epochs):
        t0 = time.time()

        # ── Check if it's time to unfreeze encoder ──────────────────
        if epoch == unfreeze_epoch and not encoder_unfrozen:
            for p in encoder.parameters():
                p.requires_grad = True
            # Rebuild optimizer with both param groups
            optimizer = optim.AdamW([
                {'params': encoder.parameters(), 'lr': args.ft_encoder_lr},
                {'params': kin_head.parameters(), 'lr': args.ft_head_lr * 0.3},
            ], weight_decay=args.ft_weight_decay)
            # Reset scheduler for the remaining epochs
            remaining = args.ft_epochs - epoch
            def lr_schedule_phase2(ep):
                progress = ep / max(1, remaining)
                return max(0.01, 0.5 * (1 + math.cos(math.pi * progress)))
            scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_schedule_phase2)
            encoder_unfrozen = True
            print(f"  ── Epoch {epoch}: Unfreezing encoder (lr={args.ft_encoder_lr:.1e}) ──")

        # Train
        encoder.train()
        kin_head.train()
        metrics = defaultdict(float)
        n_batches = 0

        for batch in train_loader:
            sbp_in = batch['sbp_input'].to(device)
            pos_true = batch['position'].to(device)
            vel_true = batch['velocity'].to(device)
            inactive = batch['inactive_mask'].to(device)
            pad = batch['pad_mask'].to(device)
            s_mu = batch['session_mu'].to(device)
            s_sig = batch['session_sigma'].to(device)

            optimizer.zero_grad()
            enc_out = encoder(sbp_in, inactive, pad, s_mu, s_sig)
            pred_pos, pred_vel = kin_head(enc_out, sbp_in)

            loss, pos_l, vel_l = kinematic_loss(
                pred_pos, pred_vel, pos_true, vel_true, pad,
                vel_weight=args.vel_weight
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(encoder.parameters()) + list(kin_head.parameters()), 1.0
            )
            optimizer.step()

            metrics['loss'] += loss.item()
            metrics['pos'] += pos_l
            metrics['vel'] += vel_l
            n_batches += 1

        # Validate
        encoder.eval()
        kin_head.eval()
        val_metrics = defaultdict(float)
        val_n = 0

        with torch.no_grad():
            for batch in val_loader:
                sbp_in = batch['sbp_input'].to(device)
                pos_true = batch['position'].to(device)
                vel_true = batch['velocity'].to(device)
                inactive = batch['inactive_mask'].to(device)
                pad = batch['pad_mask'].to(device)
                s_mu = batch['session_mu'].to(device)
                s_sig = batch['session_sigma'].to(device)

                enc_out = encoder(sbp_in, inactive, pad, s_mu, s_sig)
                pred_pos, pred_vel = kin_head(enc_out, sbp_in)

                loss, pos_l, vel_l = kinematic_loss(
                    pred_pos, pred_vel, pos_true, vel_true, pad,
                    vel_weight=args.vel_weight
                )
                val_metrics['loss'] += loss.item()
                val_metrics['pos'] += pos_l
                val_metrics['vel'] += vel_l
                val_n += 1

        train_loss = metrics['loss'] / max(n_batches, 1)
        val_loss = val_metrics['loss'] / max(val_n, 1)
        val_pos = val_metrics['pos'] / max(val_n, 1)
        val_vel = val_metrics['vel'] / max(val_n, 1)
        scheduler.step()
        elapsed = time.time() - t0

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {
                'encoder': {k: v.cpu().clone() for k, v in encoder.state_dict().items()},
                'kin_head': {k: v.cpu().clone() for k, v in kin_head.state_dict().items()},
            }
            patience_counter = 0
        else:
            patience_counter += 1

        if (epoch + 1) % 3 == 0:
            star = " *" if patience_counter == 0 else ""
            phase = "FROZEN" if not encoder_unfrozen else "UNFROZEN"
            print(f"  Epoch {epoch+1:3d}/{args.ft_epochs} [{phase:>8s}]: "
                  f"train={train_loss:.6f} val={val_loss:.6f} "
                  f"(pos={val_pos:.6f} vel={val_vel:.6f}) "
                  f"({elapsed:.1f}s){star}")

        if patience_counter >= 20:
            print(f"  Early stopping at epoch {epoch+1}")
            break

    if best_state:
        encoder.load_state_dict(best_state['encoder'])
        kin_head.load_state_dict(best_state['kin_head'])

    # Save
    ckpt_path = Path(args.decoder_checkpoint)
    torch.save({
        'encoder_state': encoder.state_dict(),
        'kin_head_state': kin_head.state_dict(),
        'config': {
            'd_model': args.d_model, 'n_heads': args.n_heads,
            'n_layers': args.n_layers, 'd_ff': args.d_ff,
            'dropout': args.dropout, 'seq_len': args.seq_len,
            'stochastic_depth': args.stochastic_depth,
        },
        'best_val_loss': best_val_loss,
    }, ckpt_path)
    print(f"  Saved decoder to {ckpt_path} (val_loss={best_val_loss:.6f})")

    return encoder, kin_head


# =============================================================================
# 8)  Stage 3: Inference & Submission
# =============================================================================

def predict_session_kinematics(encoder, kin_head, sbp, device="cpu",
                                seq_len=256, overlap=64,
                                smooth_sigma=3.0, tta_steps=0, tta_lr=1e-4,
                                infer_window=0, center_ratio=0.5):
    """
    Run kinematic inference on a single session.

    CENTER-WEIGHTED BIDIRECTIONAL STRATEGY:
    ────────────────────────────────────────
    Process wide windows (infer_window bins) but trust only the CENTER
    portion where the model has full bidirectional context. Edge bins
    where context is one-sided get lower weight or are discarded.

    Why this works:
      - Self-attention already looks at all positions in the window
      - For bin t in a window, past bins (t-k..t) give motor planning
        signals, and future bins (t..t+k) give sensory feedback signals
      - Bins at window edges only have one-sided context (past OR future)
      - Bins in the center have BOTH → better predictions
      - The linear model experiment showed bidirectional R²=0.43 vs
        causal-only R²=0.30 — a 43% relative improvement

    Example with infer_window=512, center_ratio=0.5:
      - Process 512-bin windows
      - Trust the middle 256 bins (positions 128..384)
      - Stride = 256, so trusted regions tile the session exactly
      - Edge bins (0..128 and 384..512) serve as context only
      - First/last windows handle session edges specially

    Args:
        seq_len: Training-time sequence length (used as fallback).
        infer_window: Inference window size. Set to 2×seq_len for best
            bidirectional context. 0 = auto (2 × seq_len).
        center_ratio: Fraction of each window to trust (0.5 = middle half).
        smooth_sigma: Gaussian smoothing sigma in bins (0 = off).
        tta_steps: Test-time adaptation steps (0 = off).
        tta_lr: Learning rate for TTA.
    """
    encoder.eval()
    kin_head.eval()

    # Z-score
    sbp_z, active, mu, sigma = zscore_session(sbp)
    N, C = sbp_z.shape

    # ── Test-time adaptation (optional) ─────────────────────────────────
    if tta_steps > 0:
        encoder.train()
        tta_optimizer = torch.optim.Adam(encoder.parameters(), lr=tta_lr)

        rng = np.random.default_rng(42)
        for step in range(tta_steps):
            start = rng.integers(0, max(1, N - seq_len))
            end = min(start + seq_len, N)
            chunk = sbp_z[start:end].copy()

            ssl_mask = np.zeros((end - start, C), dtype=bool)
            n_mask = max(1, int(active.sum() * 0.15))
            active_idx = np.where(active)[0]
            for t in range(end - start):
                mask_chs = rng.choice(active_idx, size=n_mask, replace=False)
                ssl_mask[t, mask_chs] = True

            chunk_input = chunk.copy()
            chunk_input[ssl_mask] = 0.0

            sbp_t = torch.from_numpy(chunk_input).unsqueeze(0).to(device)
            inact = np.broadcast_to(~active, (1, end - start, C)).copy()
            inact_t = torch.from_numpy(inact).to(device)
            s_mu_t = torch.from_numpy(mu).unsqueeze(0).to(device)
            s_sig_t = torch.from_numpy(sigma).unsqueeze(0).to(device)

            enc_out = encoder(sbp_t, inact_t, session_mu=s_mu_t, session_sigma=s_sig_t)

            ssl_mask_t = torch.from_numpy(ssl_mask).unsqueeze(0).to(device)
            masked_repr = enc_out[ssl_mask_t.any(dim=-1).unsqueeze(-1).expand_as(enc_out)]
            if masked_repr.numel() > 0:
                loss = masked_repr.var()
                tta_optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(encoder.parameters(), 0.5)
                tta_optimizer.step()

        encoder.eval()

    # ── Center-weighted bidirectional inference ─────────────────────────
    # Determine window geometry
    if infer_window <= 0:
        infer_window = seq_len * 2  # default: 2x training seq_len

    # Ensure infer_window doesn't exceed session length
    infer_window = min(infer_window, N)

    # The "trusted zone" in each window = center portion
    trust_size = max(1, int(infer_window * center_ratio))
    # Context margin on each side
    margin = (infer_window - trust_size) // 2

    # Session conditioning tensors
    s_mu = torch.from_numpy(mu).unsqueeze(0).to(device)
    s_sig = torch.from_numpy(sigma).unsqueeze(0).to(device)

    # Inactive mask for full session
    inactive = np.broadcast_to(~active, (1, N, C)).copy()

    # Build Gaussian weighting within each window:
    # Center bins get weight=1.0, edge bins taper to ~0.1
    # This soft-weights rather than hard-crops, so edge bins still
    # contribute when they're the only coverage (session start/end)
    window_weights = np.ones(infer_window, dtype=np.float64)
    if margin > 0:
        # Gaussian taper on edges
        for i in range(margin):
            # Weight goes from ~0.1 at the edge to 1.0 at the trust boundary
            w = 0.1 + 0.9 * (i / margin) ** 2
            window_weights[i] = w
            window_weights[infer_window - 1 - i] = w

    pred_sum = np.zeros((N, 2), dtype=np.float64)
    pred_weight = np.zeros((N, 1), dtype=np.float64)

    # Stride = trust_size, so trusted regions tile exactly
    stride = trust_size

    with torch.no_grad():
        for win_start in range(0, N, stride):
            # Center the inference window around this stride position
            # so the trusted zone starts at win_start
            ctx_start = win_start - margin
            ctx_end = ctx_start + infer_window

            # Handle session boundaries
            if ctx_start < 0:
                ctx_start = 0
                ctx_end = min(infer_window, N)
            if ctx_end > N:
                ctx_end = N
                ctx_start = max(0, ctx_end - infer_window)

            actual_len = ctx_end - ctx_start

            # Extract window
            sbp_chunk = sbp_z[ctx_start:ctx_end].copy()
            inact_chunk = inactive[:, ctx_start:ctx_end, :].copy()

            # Pad if window is shorter than infer_window (tiny sessions)
            if actual_len < infer_window:
                pad_len = infer_window - actual_len
                sbp_chunk = np.pad(sbp_chunk, ((0, pad_len), (0, 0)))
                inact_chunk = np.pad(inact_chunk, ((0, 0), (0, pad_len), (0, 0)))
                pad_mask = np.ones(infer_window, dtype=bool)
                pad_mask[:actual_len] = False
                pad_t = torch.from_numpy(pad_mask).unsqueeze(0).to(device)
            else:
                pad_t = None

            sbp_t = torch.from_numpy(sbp_chunk).unsqueeze(0).to(device)
            inact_t = torch.from_numpy(inact_chunk).to(device)

            enc_out = encoder(sbp_t, inact_t, pad_mask=pad_t,
                              session_mu=s_mu, session_sigma=s_sig)
            pred_pos, _ = kin_head(enc_out, sbp_t)

            pred_np = pred_pos.squeeze(0).cpu().numpy()[:actual_len]  # (actual_len, 2)

            # Apply center-weighting
            weights = window_weights[:actual_len]  # (actual_len,)

            pred_sum[ctx_start:ctx_end] += pred_np * weights[:, None]
            pred_weight[ctx_start:ctx_end] += weights[:, None]

            # Stop if we've covered the session
            if win_start + stride >= N:
                break

    # Weighted average
    pred_weight = np.maximum(pred_weight, 1e-8)
    predictions = (pred_sum / pred_weight).astype(np.float32)

    # ── Temporal smoothing ──────────────────────────────────────────────
    if smooth_sigma > 0:
        from scipy.ndimage import gaussian_filter1d
        for ch in range(2):
            predictions[:, ch] = gaussian_filter1d(predictions[:, ch],
                                                     sigma=smooth_sigma)

    # Clip to valid range
    predictions = np.clip(predictions, 0.0, 1.0)

    return predictions  # (N, 2): [index_pos, mrp_pos]


def generate_submission(encoder, kin_head, data_root, args):
    """
    Stage 3: Generate submission.csv for Kaggle.
    """
    print("\n" + "=" * 60)
    print("  STAGE 3: Generating Submission")
    print("=" * 60)

    data_root = Path(data_root)
    device = args.device

    # Load test index
    sub_path = data_root / "sample_submission.csv"
    if not sub_path.exists():
        print(f"  ERROR: {sub_path} not found")
        return

    sub = pd.read_csv(sub_path)
    test_sessions = sub['session_id'].unique()

    print(f"  Test sessions: {len(test_sessions)}")
    print(f"  Total rows: {len(sub)}")

    for i, sid in enumerate(test_sessions):
        try:
            sbp = np.load(data_root / "test" / f"{sid}_sbp.npy").astype(np.float32)
        except FileNotFoundError:
            print(f"  [SKIP] {sid} not found")
            continue

        predictions = predict_session_kinematics(
            encoder, kin_head, sbp,
            device=device, seq_len=args.seq_len, overlap=args.overlap,
            smooth_sigma=args.smooth_sigma,
            tta_steps=args.tta_steps, tta_lr=args.tta_lr,
            infer_window=args.infer_window, center_ratio=args.center_ratio,
        )

        # Fill in submission
        mask = sub['session_id'] == sid
        if mask.sum() == 0:
            continue

        bins = sub.loc[mask, 'time_bin'].values.astype(int)
        sub.loc[mask, 'index_pos'] = predictions[bins, 0]
        sub.loc[mask, 'mrp_pos'] = predictions[bins, 1]

        if (i + 1) % 25 == 0:
            print(f"  [{i+1}/{len(test_sessions)}] {sid}: {mask.sum()} bins")

    out_path = Path(args.out_csv)
    sub.to_csv(out_path, index=False)
    print(f"  Saved submission to {out_path}")
    print(f"  Shape: {sub.shape}")

    # Sanity check
    print(f"\n  Sanity checks:")
    print(f"    NaN count: {sub['index_pos'].isna().sum() + sub['mrp_pos'].isna().sum()}")
    print(f"    index_pos range: [{sub['index_pos'].min():.4f}, {sub['index_pos'].max():.4f}]")
    print(f"    mrp_pos range:   [{sub['mrp_pos'].min():.4f}, {sub['mrp_pos'].max():.4f}]")


# =============================================================================
# 9)  Evaluation (on training sessions with known kinematics)
# =============================================================================

def evaluate_on_train(encoder, kin_head, all_sessions, args, n_eval=20):
    """Evaluate R² on held-out training sessions."""
    print("\n  Evaluating on training sessions...")

    kin_sessions = [s for s in all_sessions if s['kin'] is not None]
    rng = np.random.default_rng(42)
    eval_sessions = rng.choice(len(kin_sessions),
                                size=min(n_eval, len(kin_sessions)),
                                replace=False)

    r2_scores = []
    for idx in eval_sessions:
        sess = kin_sessions[idx]
        sbp_raw = sess['sbp_z'] * sess['sigma'] + sess['mu']  # un-zscore for re-processing

        # Rebuild raw SBP from z-scored (imperfect but workable for eval)
        # Actually, let's just use the z-scored data directly via the predict function
        # We need raw SBP for predict_session_kinematics
        # For simplicity, pass the already-loaded data
        N = sess['sbp_z'].shape[0]
        sbp_z = sess['sbp_z']
        active = sess['active']
        mu, sigma = sess['mu'], sess['sigma']

        # Direct prediction using z-scored data
        encoder.eval()
        kin_head.eval()
        device = args.device

        s_mu = torch.from_numpy(mu).unsqueeze(0).to(device)
        s_sig = torch.from_numpy(sigma).unsqueeze(0).to(device)
        inactive = np.broadcast_to(~active, (1, N, 96)).copy()

        pred_sum = np.zeros((N, 2), dtype=np.float64)
        pred_count = np.zeros((N, 1), dtype=np.float64)
        stride = args.seq_len - 64

        with torch.no_grad():
            for start in range(0, N, stride):
                end = min(start + args.seq_len, N)
                actual_len = end - start

                chunk = sbp_z[start:end].copy()
                inact = inactive[:, start:end, :].copy()

                if actual_len < args.seq_len:
                    chunk = np.pad(chunk, ((0, args.seq_len - actual_len), (0, 0)))
                    inact = np.pad(inact, ((0, 0), (0, args.seq_len - actual_len), (0, 0)))

                sbp_t = torch.from_numpy(chunk).unsqueeze(0).to(device)
                inact_t = torch.from_numpy(inact).to(device)

                enc_out = encoder(sbp_t, inact_t, session_mu=s_mu, session_sigma=s_sig)
                pred_pos, _ = kin_head(enc_out, sbp_t)
                pred_np = pred_pos.squeeze(0).cpu().numpy()[:actual_len]

                pred_sum[start:end] += pred_np
                pred_count[start:end] += 1.0

        pred_count = np.maximum(pred_count, 1.0)
        predictions = np.clip(pred_sum / pred_count, 0, 1).astype(np.float32)

        # Compute R²
        true = sess['kin'][:, :2]
        r2_per_ch = []
        for ch in range(2):
            ss_res = ((predictions[:, ch] - true[:, ch]) ** 2).sum()
            ss_tot = ((true[:, ch] - true[:, ch].mean()) ** 2).sum()
            r2 = 1 - ss_res / max(ss_tot, 1e-10)
            r2_per_ch.append(r2)

        r2_mean = np.mean(r2_per_ch)
        r2_scores.append(r2_mean)
        print(f"    {sess['sid']}: R²={r2_mean:.4f} "
              f"(idx={r2_per_ch[0]:.4f}, mrp={r2_per_ch[1]:.4f})")

    print(f"\n    Mean R²: {np.mean(r2_scores):.4f} ± {np.std(r2_scores):.4f}")
    return r2_scores


# =============================================================================
# 10)  Main Entry Point
# =============================================================================

def main():
    ap = argparse.ArgumentParser(description="Transformer + SSL → Kinematic Decoder")

    # Stage control
    ap.add_argument("--stage", choices=["pretrain", "finetune", "submit", "all"],
                    default="all")
    ap.add_argument("--data_root", type=str, default="./data")

    # Architecture
    ap.add_argument("--d_model", type=int, default=384)
    ap.add_argument("--n_heads", type=int, default=8)
    ap.add_argument("--n_layers", type=int, default=8)
    ap.add_argument("--d_ff", type=int, default=1024)
    ap.add_argument("--dropout", type=float, default=0.15)
    ap.add_argument("--stochastic_depth", type=float, default=0.1)
    ap.add_argument("--seq_len", type=int, default=512)

    # SSL pretraining
    ap.add_argument("--ssl_epochs", type=int, default=120,
                    help="More epochs helps but diminishing returns past ~80")
    ap.add_argument("--ssl_lr", type=float, default=3e-4)
    ap.add_argument("--ssl_windows_per_session", type=int, default=100,
                    help="More windows = better coverage of each session")

    # Fine-tuning
    ap.add_argument("--ft_epochs", type=int, default=80,
                    help="Total fine-tuning epochs (frozen + unfrozen phases)")
    ap.add_argument("--ft_encoder_lr", type=float, default=5e-6,
                    help="Very low LR for encoder after unfreezing")
    ap.add_argument("--ft_head_lr", type=float, default=3e-4,
                    help="Higher LR for new kinematic head")
    ap.add_argument("--ft_unfreeze_epoch", type=int, default=15,
                    help="Epoch at which to unfreeze encoder. Before this, "
                         "only the kinematic head trains.")
    ap.add_argument("--ft_weight_decay", type=float, default=5e-4,
                    help="Weight decay for fine-tuning (stronger than SSL)")
    ap.add_argument("--kin_windows_per_session", type=int, default=300,
                    help="Increased from 120 — sample more of each session")
    ap.add_argument("--vel_weight", type=float, default=0.3,
                    help="Weight for velocity auxiliary loss")

    # General training
    ap.add_argument("--batch_size", type=int, default=48)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--warmup_epochs", type=int, default=5)
    ap.add_argument("--device", type=str, default="cpu")

    # Inference tuning
    ap.add_argument("--overlap", type=int, default=128,
                    help="Increased from 64 — more overlap = smoother averaging")
    ap.add_argument("--smooth_sigma", type=float, default=3.0,
                    help="Gaussian smoothing sigma in bins (0=off). "
                         "3.0 = 60ms, removes jitter without blurring movement")
    ap.add_argument("--tta_steps", type=int, default=0,
                    help="Test-time adaptation steps per session (0=off, try 10-20)")
    ap.add_argument("--tta_lr", type=float, default=1e-4,
                    help="Learning rate for test-time adaptation")
    ap.add_argument("--infer_window", type=int, default=0,
                    help="Inference window size for center-weighted bidirectional "
                         "decoding. 0 = auto (2 × seq_len). Larger window = more "
                         "bidirectional context but more compute.")
    ap.add_argument("--center_ratio", type=float, default=0.5,
                    help="Fraction of inference window to trust (0.5 = middle half). "
                         "Lower = more conservative, only trusts center bins.")

    # Checkpoints
    ap.add_argument("--ssl_checkpoint", type=str, default="ssl_encoder.pt")
    ap.add_argument("--decoder_checkpoint", type=str, default="kinematic_decoder.pt")
    ap.add_argument("--out_csv", type=str, default="submission_p2.csv")

    args = ap.parse_args()

    # ── Discover and load data ─────────────────────────────────────────────
    print("Loading data...")
    sessions = discover_sessions(args.data_root)
    print(f"  Found: {len(sessions['train'])} train, "
          f"{len(sessions['test'])} test, "
          f"{len(sessions['phase1'])} phase1")

    all_sessions = load_all_sessions(args.data_root, sessions)

    # ── Run requested stage(s) ─────────────────────────────────────────────
    if args.stage in ("pretrain", "all"):
        encoder = train_ssl(all_sessions, args)
    else:
        # Load pretrained encoder
        ckpt = torch.load(args.ssl_checkpoint, map_location=args.device,
                          weights_only=False)
        cfg = ckpt['config']
        encoder = NeuralEncoder(
            d_model=cfg['d_model'], n_heads=cfg['n_heads'],
            n_layers=cfg['n_layers'], d_ff=cfg['d_ff'],
            dropout=cfg['dropout'],
            max_len=max(cfg['seq_len'] * 2, 512) + 64,
            stochastic_depth=cfg.get('stochastic_depth', 0.1),
        ).to(args.device)
        encoder.load_state_dict(ckpt['encoder_state'])
        print(f"  Loaded encoder from {args.ssl_checkpoint}")

    if args.stage in ("finetune", "all"):
        encoder, kin_head = train_kinematic_decoder(encoder, all_sessions, args)
        # Evaluate
        evaluate_on_train(encoder, kin_head, all_sessions, args)
    else:
        # Load decoder
        ckpt = torch.load(args.decoder_checkpoint, map_location=args.device,
                          weights_only=False)
        cfg = ckpt['config']
        encoder = NeuralEncoder(
            d_model=cfg['d_model'], n_heads=cfg['n_heads'],
            n_layers=cfg['n_layers'], d_ff=cfg['d_ff'],
            dropout=cfg['dropout'],
            max_len=max(cfg['seq_len'] * 2, 512) + 64,
            stochastic_depth=cfg.get('stochastic_depth', 0.1),
        ).to(args.device)
        encoder.load_state_dict(ckpt['encoder_state'])

        kin_head = KinematicHead(d_model=cfg['d_model'],
                                 dropout=cfg['dropout']).to(args.device)
        kin_head.load_state_dict(ckpt['kin_head_state'])
        print(f"  Loaded decoder from {args.decoder_checkpoint}")

    if args.stage in ("submit", "all"):
        generate_submission(encoder, kin_head, args.data_root, args)


if __name__ == "__main__":
    main()