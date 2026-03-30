"""
prepare_data.py — Training Data Cache, Chronological Splits & Drift Analysis
=============================================================================

This script builds a self-contained, reproducible data cache from the raw
competition data.  It is designed to run once (or re-run when you change
settings), producing artifacts that the MAE training code can consume without
ever touching the raw .npy files again.

Output structure (all under <data_root>/prepared/):

    prepared/
    ├── manifest.csv              # one row per trial, all metadata + stats
    ├── splits.json               # train/val fold assignments (chronological)
    ├── drift/
    │   ├── <sid>_drift.npy       # (N, 96) per-bin drift estimate
    │   ├── <sid>_residual.npy    # (N, 96) SBP - drift  (z-scored)
    │   └── <sid>_stats.npz       # mu, sigma, drift_trial_means
    ├── trials/
    │   ├── <sid>_t<tid>.npz      # per-trial: residual, kin, mask-template, meta
    │   └── ...
    ├── plots/
    │   ├── drift_overview.png
    │   ├── <sid>_session.png     # per-session compact overview
    │   └── <sid>_drift.png       # per-session drift detail
    └── session_summary.csv       # per-session aggregate stats for quick reference

Usage:
    python prepare_data.py --data_root ./data --context_bins 64 --drift_window 15
    python prepare_data.py --data_root ./data --plot_only   # just regenerate plots
"""

import argparse
import json
import time
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd

# ── matplotlib (non-interactive) ────────────────────────────────────────────
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# Optional scipy for spline drift; falls back to moving average
try:
    from scipy.interpolate import UnivariateSpline
    from scipy.ndimage import uniform_filter1d
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False


# =============================================================================
# 1)  I/O helpers
# =============================================================================

def load_train_session(data_root, sid):
    d = data_root / "train"
    sbp = np.load(d / f"{sid}_sbp.npy").astype(np.float64)
    kin = np.load(d / f"{sid}_kinematics.npy").astype(np.float64)
    ti  = np.load(d / f"{sid}_trial_info.npz")
    starts = ti["start_bins"].astype(int)
    ends   = ti["end_bins"].astype(int)
    return sbp, kin, starts, ends


def load_test_session(data_root, sid):
    d = data_root / "test"
    sbp_m = np.load(d / f"{sid}_sbp_masked.npy").astype(np.float64)
    mask  = np.load(d / f"{sid}_mask.npy").astype(bool)
    kin   = np.load(d / f"{sid}_kinematics.npy").astype(np.float64)
    ti    = np.load(d / f"{sid}_trial_info.npz")
    starts = ti["start_bins"].astype(int)
    ends   = ti["end_bins"].astype(int)
    return sbp_m, mask, kin, starts, ends


# =============================================================================
# 2)  Drift estimation
# =============================================================================

def estimate_drift(sbp, starts, ends, drift_window=15):
    """
    Estimate per-channel slow drift as a smoothed trial-mean trajectory.

    Steps:
        1. Compute mean SBP per trial per channel  → (n_trials, 96)
        2. Smooth across trials with a moving-average window
           (or spline if scipy is available)
        3. Interpolate back to per-bin resolution (piece-wise constant
           within each trial, matching the trial-mean level)

    Returns:
        drift    : (N, 96) slow drift component
        residual : (N, 96) sbp - drift
        trial_means : (n_trials, 96) raw trial means (saved for inspection)
    """
    N, C = sbp.shape
    n_trials = len(starts)

    # ── step 1: trial means ─────────────────────────────────────────────────
    trial_means = np.zeros((n_trials, C), dtype=np.float64)
    trial_centers = np.zeros(n_trials, dtype=np.float64)  # time centre of each trial
    for i in range(n_trials):
        s, e = starts[i], ends[i]
        trial_means[i] = sbp[s:e].mean(axis=0)
        trial_centers[i] = (s + e) / 2.0

    # ── step 2: smooth across trials ────────────────────────────────────────
    hw = max(1, drift_window // 2)
    smoothed_means = np.zeros_like(trial_means)

    if HAS_SCIPY and n_trials > drift_window * 2:
        # Use a smoothing spline (one per channel)
        for ch in range(C):
            try:
                # s controls smoothness; larger = smoother
                spl = UnivariateSpline(trial_centers, trial_means[:, ch],
                                       s=n_trials * 0.5, k=3)
                smoothed_means[:, ch] = spl(trial_centers)
            except Exception:
                # fallback to moving average
                smoothed_means[:, ch] = uniform_filter1d(
                    trial_means[:, ch], size=drift_window, mode="nearest"
                )
    else:
        # Simple moving average across trial index
        for ch in range(C):
            padded = np.pad(trial_means[:, ch], hw, mode="edge")
            smoothed_means[:, ch] = np.convolve(
                padded, np.ones(2 * hw + 1) / (2 * hw + 1), mode="valid"
            )[:n_trials]

    # ── step 3: expand back to per-bin ──────────────────────────────────────
    drift = np.zeros((N, C), dtype=np.float64)
    for i in range(n_trials):
        s, e = starts[i], ends[i]
        drift[s:e] = smoothed_means[i]

    residual = sbp - drift
    return drift, residual, trial_means, smoothed_means


# =============================================================================
# 3)  Chronological split design
# =============================================================================

def build_chronological_splits(meta, n_folds=5, val_ratio=0.15):
    """
    Build chronological validation splits that mirror the test-set difficulty
    distribution (easy/medium/hard based on temporal distance from train).

    Strategy:
        - Primary split: hold out the LAST ~15% of training sessions by day.
          This simulates the "hard" extrapolation setting.
        - K-fold variant: rolling-origin folds where each fold's val set is a
          contiguous chronological block.
        - Also creates a "difficulty-aware" split with a mix of near and far
          sessions held out as val.

    Returns dict of split definitions, each mapping session_id -> "train"/"val".
    """
    train_meta = meta[meta["split"] == "train"].sort_values("day").reset_index(drop=True)
    n = len(train_meta)
    all_sids = train_meta["session_id"].tolist()
    all_days = train_meta["day"].values

    splits = {}

    # ── Split A: chronological tail hold-out ────────────────────────────────
    n_val = max(1, int(n * val_ratio))
    val_sids_tail = set(all_sids[-n_val:])
    splits["chrono_tail"] = {
        sid: ("val" if sid in val_sids_tail else "train")
        for sid in all_sids
    }

    # ── Split B: rolling-origin k-fold ──────────────────────────────────────
    fold_size = n // n_folds
    for fold in range(n_folds):
        val_start = fold * fold_size
        val_end = min(val_start + fold_size, n)
        val_sids = set(all_sids[val_start:val_end])
        splits[f"fold_{fold}"] = {
            sid: ("val" if sid in val_sids else "train")
            for sid in all_sids
        }

    # ── Split C: difficulty-aware (mix of near + far) ───────────────────────
    # Hold out ~5% from early sessions (easy), ~5% from middle (medium),
    # ~5% from late (hard)
    rng = np.random.default_rng(42)
    n_each = max(1, int(n * 0.05))
    third = max(1, n // 3)
    mixed_val = set()
    for chunk in [all_sids[:third], all_sids[third:2*third], all_sids[2*third:]]:
        if len(chunk) > 0:
            take = min(n_each, len(chunk))
            mixed_val |= set(rng.choice(chunk, take, replace=False))
    splits["difficulty_aware"] = {
        sid: ("val" if sid in mixed_val else "train")
        for sid in all_sids
    }

    # Summary
    for name, assignment in splits.items():
        nv = sum(1 for v in assignment.values() if v == "val")
        nt = sum(1 for v in assignment.values() if v == "train")
        # Get day range of val sessions
        val_days = [all_days[i] for i, sid in enumerate(all_sids)
                    if assignment[sid] == "val"]
        if val_days:
            print(f"  Split '{name}': {nt} train, {nv} val "
                  f"(val days {min(val_days)}-{max(val_days)})")

    return splits


# =============================================================================
# 4)  Per-trial cache builder
# =============================================================================

def cache_session_trials(
    sid, sbp, kin, starts, ends, day,
    drift, residual, mu, sigma,
    out_trials_dir, context_bins=64
):
    """
    Save per-trial cache files.  Each .npz contains everything needed to
    construct a training window for that trial:

        - residual_window : (window_len, 96)  z-scored residual within
                            [trial_start - context, trial_end + context]
        - kin_window       : (window_len, 4)
        - trial_offset     : start of the trial within the window
        - trial_len        : length of the trial
        - window_len       : total window length
        - session_mu/sigma : (96,) for un-z-scoring at inference
        - drift_window     : (window_len, 96) drift within the window
        - day              : recording day

    The window is sized to always contain the FULL trial plus context on
    each side, never truncated.
    """
    N = sbp.shape[0]
    n_trials = len(starts)

    # Z-score the residual using session-level stats on the residual
    res_mu = residual.mean(axis=0)
    res_sd = residual.std(axis=0) + 1e-8
    residual_z = ((residual - res_mu) / res_sd).astype(np.float32)
    var = res_sd ** 2  # for NMSE-aware loss

    records = []

    for tid in range(n_trials):
        ts, te = int(starts[tid]), int(ends[tid])
        trial_len = te - ts

        # Window: always include full trial + context on each side
        win_start = max(0, ts - context_bins)
        win_end = min(N, te + context_bins)
        window_len = win_end - win_start
        trial_offset = ts - win_start  # where the trial starts in the window

        fname = f"{sid}_t{tid:03d}.npz"
        np.savez_compressed(
            out_trials_dir / fname,
            residual_window=residual_z[win_start:win_end],    # (W, 96) float32
            kin_window=kin[win_start:win_end].astype(np.float32),  # (W, 4)
            drift_window=drift[win_start:win_end].astype(np.float32),  # (W, 96)
            trial_offset=np.int32(trial_offset),
            trial_len=np.int32(trial_len),
            window_len=np.int32(window_len),
            session_mu=mu.astype(np.float32),       # (96,)
            session_sigma=sigma.astype(np.float32),  # (96,)
            res_mu=res_mu.astype(np.float32),        # (96,)
            res_sigma=res_sd.astype(np.float32),     # (96,)
            var=var.astype(np.float32),              # (96,)
            day=np.int32(day),
        )

        records.append({
            "session_id": sid,
            "trial_id": tid,
            "day": day,
            "trial_start": ts,
            "trial_end": te,
            "trial_len": trial_len,
            "window_start": win_start,
            "window_end": win_end,
            "window_len": window_len,
            "trial_offset": trial_offset,
            "context_before": trial_offset,
            "context_after": window_len - trial_offset - trial_len,
            "mean_sbp": float(sbp[ts:te].mean()),
            "std_sbp": float(sbp[ts:te].std()),
            "mean_drift": float(drift[ts:te].mean()),
            "cache_file": fname,
        })

    return records


# =============================================================================
# 5)  Drift visualisation
# =============================================================================

STYLE = {
    "sbp_cmap": "inferno",
    "dpi": 140,
    "kin_colors": ["#2196F3", "#FF9800", "#4CAF50", "#E91E63"],
    "kin_names": ["Index pos", "MRP pos", "Index vel", "MRP vel"],
}


def plot_session_compact(sbp, kin, starts, ends, sid, day, out_path):
    """Quick session overview: SBP heatmap + kinematics."""
    N, C = sbp.shape
    vmin, vmax = np.percentile(sbp[sbp > 0] if (sbp > 0).any() else sbp, [2, 98])
    ds = max(1, N // 2000)

    fig, axes = plt.subplots(2, 1, figsize=(14, 5),
                             gridspec_kw={"height_ratios": [3, 1]})
    fig.suptitle(f"{sid} — Day {day} — {N} bins — {len(starts)} trials",
                 fontsize=11, fontweight="bold")

    axes[0].imshow(sbp[::ds].T, aspect="auto", cmap=STYLE["sbp_cmap"],
                   vmin=vmin, vmax=vmax, interpolation="nearest")
    axes[0].set_ylabel("Channel")
    axes[0].set_xlabel(f"Time bin (×{ds})")

    t_sec = np.arange(N) / 50.0
    for ki in range(2):
        axes[1].plot(t_sec, kin[:, ki], color=STYLE["kin_colors"][ki],
                     linewidth=0.5, alpha=0.8, label=STYLE["kin_names"][ki])
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Position")
    axes[1].legend(fontsize=7, ncol=2)

    plt.savefig(out_path, dpi=100, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_session_drift(sbp, drift, residual, trial_means, smoothed_means,
                       starts, ends, sid, day, out_path):
    """
    Per-session drift detail: trial-mean trajectories, drift estimate,
    residual heatmap, and channel-level drift magnitude.
    """
    N, C = sbp.shape
    n_trials = len(starts)
    trial_idx = np.arange(n_trials)

    fig = plt.figure(figsize=(18, 14))
    fig.suptitle(f"{sid} — Day {day} — Drift Analysis", fontsize=13, fontweight="bold")
    gs = GridSpec(3, 3, figure=fig, hspace=0.38, wspace=0.3,
                  height_ratios=[1.5, 1.5, 1])

    # ── A: Trial-mean SBP heatmap (raw) ─────────────────────────────────────
    ax = fig.add_subplot(gs[0, :2])
    im = ax.imshow(trial_means.T, aspect="auto", cmap="inferno", interpolation="nearest")
    ax.set_ylabel("Channel")
    ax.set_xlabel("Trial index")
    ax.set_title("A) Per-Trial Mean SBP (raw)")
    plt.colorbar(im, ax=ax, shrink=0.7)

    # ── B: Smoothed drift heatmap ───────────────────────────────────────────
    ax = fig.add_subplot(gs[0, 2])
    # Show a few example channels
    example_chs = [0, 24, 48, 72, 95]
    for ch in example_chs:
        ax.plot(trial_idx, trial_means[:, ch], alpha=0.25, linewidth=0.5)
        ax.plot(trial_idx, smoothed_means[:, ch], linewidth=1.5,
                label=f"Ch {ch}")
    ax.set_xlabel("Trial index")
    ax.set_ylabel("Mean SBP")
    ax.set_title("B) Drift Estimate (sample channels)")
    ax.legend(fontsize=6, ncol=2)

    # ── C: Residual heatmap ─────────────────────────────────────────────────
    ax = fig.add_subplot(gs[1, :2])
    ds = max(1, N // 2000)
    res_clip = np.clip(residual, *np.percentile(residual, [1, 99]))
    im = ax.imshow(res_clip[::ds].T, aspect="auto", cmap="RdBu_r",
                   interpolation="nearest")
    ax.set_ylabel("Channel")
    ax.set_xlabel(f"Time bin (×{ds})")
    ax.set_title("C) Residual (SBP − drift)")
    plt.colorbar(im, ax=ax, shrink=0.7)

    # ── D: Global mean SBP vs drift ────────────────────────────────────────
    ax = fig.add_subplot(gs[1, 2])
    global_trial_mean = trial_means.mean(axis=1)
    global_smoothed = smoothed_means.mean(axis=1)
    ax.plot(trial_idx, global_trial_mean, ".", markersize=2, alpha=0.4,
            color="steelblue", label="Raw trial mean")
    ax.plot(trial_idx, global_smoothed, "-", linewidth=1.5, color="red",
            label="Drift estimate")
    ax.set_xlabel("Trial index")
    ax.set_ylabel("Mean SBP (all ch)")
    ax.set_title("D) Session-Level Drift")
    ax.legend(fontsize=7)

    # ── E: Per-channel drift magnitude ──────────────────────────────────────
    ax = fig.add_subplot(gs[2, 0])
    drift_range = smoothed_means.max(axis=0) - smoothed_means.min(axis=0)
    ax.bar(range(C), drift_range, color="coral", width=1.0, edgecolor="none")
    ax.set_xlabel("Channel")
    ax.set_ylabel("Drift range")
    ax.set_title("E) Per-Channel Drift Magnitude")

    # ── F: Residual std per channel ─────────────────────────────────────────
    ax = fig.add_subplot(gs[2, 1])
    ax.bar(range(C), residual.std(axis=0), color="steelblue", width=1.0,
           edgecolor="none")
    ax.set_xlabel("Channel")
    ax.set_ylabel("Residual std")
    ax.set_title("F) Residual Variability")

    # ── G: Trial length distribution ────────────────────────────────────────
    ax = fig.add_subplot(gs[2, 2])
    tl = ends - starts
    ax.hist(tl, bins=30, color="mediumpurple", edgecolor="white", linewidth=0.5)
    ax.axvline(np.median(tl), color="red", linestyle="--",
               label=f"Median={np.median(tl):.0f}")
    ax.set_xlabel("Trial length (bins)")
    ax.set_ylabel("Count")
    ax.set_title("G) Trial Lengths")
    ax.legend(fontsize=7)

    plt.savefig(out_path, dpi=STYLE["dpi"], bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_drift_overview(session_summary, meta, out_path):
    """
    Cross-session drift overview: mean SBP over days, channel stability,
    train/test distribution.
    """
    train_ss = session_summary[session_summary["split"] == "train"].sort_values("day")
    test_meta = meta[meta["split"] == "test"].sort_values("day")

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle("Cross-Session Drift Overview", fontsize=14, fontweight="bold")

    # ── A: Mean SBP over days ───────────────────────────────────────────────
    ax = axes[0, 0]
    ax.scatter(train_ss["day"], train_ss["mean_sbp"], c="steelblue", s=18,
               alpha=0.7, label="Train", zorder=3)
    if len(test_meta):
        ax.scatter(test_meta["day"],
                   [0] * len(test_meta),  # placeholder; mark x-axis positions
                   c="red", s=30, marker="^", alpha=0.7, label="Test (day only)",
                   zorder=3)
    # Trend line
    days = train_ss["day"].values.astype(float)
    means = train_ss["mean_sbp"].values
    if len(days) > 5:
        coeffs = np.polyfit(days, means, 2)
        x = np.linspace(days.min(), days.max(), 200)
        ax.plot(x, np.polyval(coeffs, x), "k--", linewidth=1.2, alpha=0.5,
                label="Quadratic trend")
    ax.set_xlabel("Day")
    ax.set_ylabel("Mean SBP")
    ax.set_title("A) Signal Amplitude Drift")
    ax.legend(fontsize=8)

    # ── B: Drift range vs day ───────────────────────────────────────────────
    ax = axes[0, 1]
    if "mean_drift_range" in train_ss.columns:
        ax.scatter(train_ss["day"], train_ss["mean_drift_range"],
                   c="coral", s=18, alpha=0.7)
        if len(train_ss) > 3:
            coeffs = np.polyfit(train_ss["day"].values.astype(float),
                                train_ss["mean_drift_range"].values, 1)
            x = np.linspace(train_ss["day"].min(), train_ss["day"].max(), 100)
            ax.plot(x, np.polyval(coeffs, x), "k--", linewidth=1, alpha=0.5)
    ax.set_xlabel("Day")
    ax.set_ylabel("Mean drift range (across channels)")
    ax.set_title("B) Within-Session Drift Magnitude")

    # ── C: Test session difficulty distribution ─────────────────────────────
    ax = axes[1, 0]
    if "days_from_nearest_train" in test_meta.columns:
        colors = {"easy": "#4CAF50", "medium": "#FF9800", "hard": "#E91E63"}
        for _, row in test_meta.iterrows():
            c = colors.get(row.get("difficulty", ""), "gray")
            ax.barh(row["session_id"], row["days_from_nearest_train"],
                    color=c, edgecolor="white", linewidth=0.5)
        ax.set_xlabel("Days from nearest train session")
        ax.set_ylabel("Test session")
        ax.set_title("C) Test Session Difficulty")
        # Legend
        from matplotlib.patches import Patch
        handles = [Patch(facecolor=c, label=l) for l, c in colors.items()]
        ax.legend(handles=handles, fontsize=8)

    # ── D: Session count per day-range ──────────────────────────────────────
    ax = axes[1, 1]
    all_days = meta["day"].values
    bins_hist = np.linspace(0, all_days.max() + 1, 25)
    train_days = meta[meta["split"] == "train"]["day"].values
    test_days = meta[meta["split"] == "test"]["day"].values
    ax.hist(train_days, bins=bins_hist, color="steelblue", alpha=0.7,
            label="Train", edgecolor="white")
    ax.hist(test_days, bins=bins_hist, color="red", alpha=0.7,
            label="Test", edgecolor="white")
    ax.set_xlabel("Day")
    ax.set_ylabel("Session count")
    ax.set_title("D) Temporal Distribution")
    ax.legend(fontsize=8)

    plt.savefig(out_path, dpi=STYLE["dpi"], bbox_inches="tight", facecolor="white")
    plt.close(fig)


# =============================================================================
# 6)  Main pipeline
# =============================================================================

def run_pipeline(args):
    data_root = Path(args.data_root)
    out_root = data_root / "prepared"
    out_trials = out_root / "trials"
    out_drift = out_root / "drift"
    out_plots = out_root / "plots"

    for d in [out_root, out_trials, out_drift, out_plots]:
        d.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(data_root / "metadata.csv")
    train_meta = meta[meta["split"] == "train"].sort_values("day").reset_index(drop=True)
    test_meta = meta[meta["split"] == "test"].sort_values("day").reset_index(drop=True)

    print(f"{'='*60}")
    print(f"  Data Preparation Pipeline")
    print(f"  {len(train_meta)} train sessions, {len(test_meta)} test sessions")
    print(f"  Output: {out_root}")
    print(f"  Drift window: {args.drift_window} trials")
    print(f"  Context bins: {args.context_bins}")
    print(f"{'='*60}\n")

    # ── Build chronological splits ──────────────────────────────────────────
    print("Building chronological splits...")
    splits = build_chronological_splits(meta, n_folds=args.n_folds)
    with open(out_root / "splits.json", "w") as f:
        json.dump(splits, f, indent=2)
    print(f"  Saved {len(splits)} split definitions\n")

    # ── Process each training session ───────────────────────────────────────
    all_manifest_rows = []
    session_summaries = []

    t_total = time.time()
    for idx, (_, row) in enumerate(train_meta.iterrows()):
        sid = row["session_id"]
        day = int(row["day"])
        t0 = time.time()

        try:
            sbp, kin, starts, ends = load_train_session(data_root, sid)
        except FileNotFoundError:
            print(f"  [{idx+1}/{len(train_meta)}] {sid}: SKIP (not found)")
            continue

        N, C = sbp.shape
        n_trials = len(starts)

        # ── Drift estimation ────────────────────────────────────────────────
        drift, residual, trial_means, smoothed_means = estimate_drift(
            sbp, starts, ends, drift_window=args.drift_window
        )

        # Session-level stats
        mu = sbp.mean(axis=0)
        sigma = sbp.std(axis=0) + 1e-8

        # Save drift artefacts
        np.save(out_drift / f"{sid}_drift.npy", drift.astype(np.float32))
        np.save(out_drift / f"{sid}_residual.npy", residual.astype(np.float32))
        np.savez_compressed(
            out_drift / f"{sid}_stats.npz",
            mu=mu.astype(np.float32),
            sigma=sigma.astype(np.float32),
            trial_means=trial_means.astype(np.float32),
            smoothed_means=smoothed_means.astype(np.float32),
        )

        # ── Cache per-trial windows ────────────────────────────────────────
        trial_records = cache_session_trials(
            sid, sbp, kin, starts, ends, day,
            drift, residual, mu, sigma,
            out_trials, context_bins=args.context_bins
        )
        all_manifest_rows.extend(trial_records)

        # ── Session summary stats ──────────────────────────────────────────
        drift_range = smoothed_means.max(axis=0) - smoothed_means.min(axis=0)
        tl = ends - starts
        session_summaries.append({
            "session_id": sid,
            "day": day,
            "split": "train",
            "n_bins": N,
            "n_trials": n_trials,
            "mean_sbp": float(sbp.mean()),
            "std_sbp": float(sbp.std()),
            "mean_drift_range": float(drift_range.mean()),
            "max_drift_range": float(drift_range.max()),
            "mean_residual_std": float(residual.std(axis=0).mean()),
            "median_trial_len": float(np.median(tl)),
            "max_trial_len": int(tl.max()),
            "mean_kin_range": float((kin.max(0) - kin.min(0)).mean()),
        })

        # ── Plots (optional) ──────────────────────────────────────────────
        if not args.skip_plots:
            if idx < args.max_plot_sessions or idx % max(1, len(train_meta) // 10) == 0:
                plot_session_compact(sbp, kin, starts, ends, sid, day,
                                     out_plots / f"{sid}_session.png")
                plot_session_drift(sbp, drift, residual, trial_means,
                                   smoothed_means, starts, ends, sid, day,
                                   out_plots / f"{sid}_drift.png")

        elapsed = time.time() - t0
        if (idx + 1) % 10 == 0 or idx == 0:
            print(f"  [{idx+1}/{len(train_meta)}] {sid} (day {day}): "
                  f"{n_trials} trials, {N} bins, "
                  f"drift_range={drift_range.mean():.3f} ({elapsed:.1f}s)")

    # ── Process test sessions (drift estimation from observed data) ─────────
    print(f"\nProcessing {len(test_meta)} test sessions...")
    for idx, (_, row) in enumerate(test_meta.iterrows()):
        sid = row["session_id"]
        day = int(row["day"])

        try:
            sbp_m, mask, kin, starts, ends = load_test_session(data_root, sid)
        except FileNotFoundError:
            print(f"  {sid}: SKIP (not found)")
            continue

        N, C = sbp_m.shape

        # For test sessions, estimate drift only from UNMASKED data
        # Replace masked values with NaN for drift estimation, then
        # use per-trial means computed only from observed channels
        sbp_for_drift = sbp_m.copy()
        sbp_for_drift[mask] = np.nan

        # Trial means using only observed entries
        n_trials = len(starts)
        trial_means_test = np.zeros((n_trials, C), dtype=np.float64)
        for i in range(n_trials):
            s, e = starts[i], ends[i]
            chunk = sbp_for_drift[s:e]
            with np.errstate(all="ignore"):
                trial_means_test[i] = np.nanmean(chunk, axis=0)
            # Fill any all-NaN channels with session mean
            nans = np.isnan(trial_means_test[i])
            if nans.any():
                obs_bins = ~mask.any(axis=1)
                if obs_bins.any():
                    trial_means_test[i, nans] = sbp_m[obs_bins].mean(axis=0)[nans]

        # Smooth (same as training)
        hw = max(1, args.drift_window // 2)
        smoothed_test = np.zeros_like(trial_means_test)
        for ch in range(C):
            padded = np.pad(trial_means_test[:, ch], hw, mode="edge")
            smoothed_test[:, ch] = np.convolve(
                padded, np.ones(2 * hw + 1) / (2 * hw + 1), mode="valid"
            )[:n_trials]

        # Expand to per-bin
        drift_test = np.zeros((N, C), dtype=np.float64)
        for i in range(n_trials):
            s, e = starts[i], ends[i]
            drift_test[s:e] = smoothed_test[i]

        np.save(out_drift / f"{sid}_drift.npy", drift_test.astype(np.float32))
        np.savez_compressed(
            out_drift / f"{sid}_stats.npz",
            trial_means=trial_means_test.astype(np.float32),
            smoothed_means=smoothed_test.astype(np.float32),
            # For test, mu/sigma from observed bins only
            mu=sbp_m[~mask.any(axis=1)].mean(axis=0).astype(np.float32),
            sigma=(sbp_m[~mask.any(axis=1)].std(axis=0) + 1e-8).astype(np.float32),
        )

        session_summaries.append({
            "session_id": sid,
            "day": day,
            "split": "test",
            "n_bins": N,
            "n_trials": n_trials,
            "mean_sbp": float(sbp_m[~mask.any(axis=1)].mean()),
            "std_sbp": float(sbp_m[~mask.any(axis=1)].std()),
            "mean_drift_range": float((smoothed_test.max(0) - smoothed_test.min(0)).mean()),
            "max_drift_range": float((smoothed_test.max(0) - smoothed_test.min(0)).max()),
            "mean_residual_std": 0.0,  # not computed for test
            "median_trial_len": float(np.median(ends - starts)),
            "max_trial_len": int((ends - starts).max()),
            "mean_kin_range": float((kin.max(0) - kin.min(0)).mean()),
        })

        print(f"  {sid} (day {day}): drift saved")

    # ── Save manifest & summaries ───────────────────────────────────────────
    manifest = pd.DataFrame(all_manifest_rows)
    manifest.to_csv(out_root / "manifest.csv", index=False)
    print(f"\nManifest: {len(manifest)} trials from "
          f"{manifest['session_id'].nunique()} sessions")

    session_df = pd.DataFrame(session_summaries)
    session_df.to_csv(out_root / "session_summary.csv", index=False)

    # ── Cross-session drift overview plot ───────────────────────────────────
    if not args.skip_plots:
        print("Generating drift overview plot...")
        plot_drift_overview(session_df, meta, out_plots / "drift_overview.png")

    total = time.time() - t_total
    print(f"\n{'='*60}")
    print(f"  Done in {total:.1f}s")
    print(f"  Manifest:  {out_root / 'manifest.csv'}")
    print(f"  Splits:    {out_root / 'splits.json'}")
    print(f"  Drift:     {out_drift}/ ({len(list(out_drift.glob('*.npy')))} files)")
    print(f"  Trials:    {out_trials}/ ({len(list(out_trials.glob('*.npz')))} files)")
    print(f"  Plots:     {out_plots}/ ({len(list(out_plots.glob('*.png')))} files)")
    print(f"{'='*60}")

    # ── Print cache size stats ──────────────────────────────────────────────
    total_bytes = sum(f.stat().st_size for f in out_root.rglob("*") if f.is_file())
    print(f"  Total cache size: {total_bytes / 1e6:.1f} MB")

    # Print trial length distribution in the manifest
    print(f"\n  Trial length stats (from manifest):")
    print(f"    min={manifest['trial_len'].min()}, "
          f"median={manifest['trial_len'].median():.0f}, "
          f"max={manifest['trial_len'].max()}, "
          f"mean={manifest['trial_len'].mean():.1f}")
    print(f"    Window length: min={manifest['window_len'].min()}, "
          f"median={manifest['window_len'].median():.0f}, "
          f"max={manifest['window_len'].max()}")


# =============================================================================
# 7)  CLI
# =============================================================================

def main():
    ap = argparse.ArgumentParser(
        description="Build training data cache with drift analysis & chronological splits"
    )
    ap.add_argument("--data_root", type=str, default="./data",
                    help="Root data directory (must contain train/, test/, metadata.csv)")
    ap.add_argument("--drift_window", type=int, default=15,
                    help="Number of trials for drift smoothing window")
    ap.add_argument("--context_bins", type=int, default=64,
                    help="Context bins on each side of trial for cached windows")
    ap.add_argument("--n_folds", type=int, default=5,
                    help="Number of folds for rolling-origin cross-validation")
    ap.add_argument("--skip_plots", action="store_true",
                    help="Skip generating plots (faster)")
    ap.add_argument("--max_plot_sessions", type=int, default=5,
                    help="Max sessions to generate detailed plots for "
                         "(always plots every 10th session too)")

    args = ap.parse_args()
    run_pipeline(args)


if __name__ == "__main__":
    main()