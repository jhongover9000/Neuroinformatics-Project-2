# Project 2 Phase 1 — Pipeline Documentation

## Preface

So basically for this phase I started with a non-DL approach because I wanted
to recreate how ASR works for EEG, and went with a linear model and regression.
This led to using Conditional Gaussian, then moving to DL using a Masked Autoencoder,
then combining the two in order to capture both linear and nonlinear relationships
in the data, as well as using both session-specific and global covariance to inform the model.

I was going to use DREDge, but an inital sweep showed that there wasn't so much drift
as there was a change in the strength of the signals, and given it was an electrode array (like a square)
spatial drift was a bit less likely.

LLMs were used to build the pipeline for CG and MAE, because that crossed into an area
I don't have expertise in. It was also used to help write this README and organize/explain the concepts.

## Overview

This project reconstructs masked Spiking Band Power (SBP) values from 96-channel intracortical Utah array recordings spanning 1,200+ days. In each of 24 test sessions, 10 trials are held out with 30 of 96 channels masked per time bin. The goal is to predict the ~469K masked SBP entries, evaluated by Normalized Mean Squared Error (NMSE).

The final approach is an **ensemble** of multiple Conditional Gaussian (CG) configurations, optionally blended with a Masked Autoencoder (MAE). The CG is the strongest individual model because the reconstruction task is fundamentally linear — inter-channel correlations are weak (mean r ≈ 0.15) and residual analysis confirmed zero recoverable nonlinear signal beyond the CG's predictions.

## Pipeline Architecture

```
Raw Data (226 train / 24 test sessions)
    │
    ├── prepare_data.py          → Drift estimation, trial caching, splits
    │       │
    │       ├── prepared/drift/       Per-session drift estimates
    │       ├── prepared/trials/      Per-trial cached windows
    │       ├── prepared/splits.json  Chronological train/val assignments
    │       └── prepared/plots/       Drift visualisation
    │
    ├── cross_session_reconstruction.py
    │       │
    │       ├── Global covariance     Pooled correlation structure (226 sessions)
    │       └── TemporalCondGaussian  Per-session conditional Gaussian imputation
    │
    ├── masked_autoencoder_v4.py → Transformer MAE with session conditioning
    │
    └── ensemble_submit_v2.py    → Blends CG configs + optional MAE → submission.csv
```

## Scripts

### `prepare_data.py` — Data Preprocessing & Caching

Builds a self-contained cache from raw competition data. Run once before any training.

**What it does:**
- Estimates per-session drift as smoothed trial-mean trajectories. The drift is amplitude-based (mean SBP drops ~42% over 1,200 days), not spatial — center-of-mass analysis confirmed no electrode displacement.
- Subtracts drift to produce residuals, then z-scores per session. The decomposition is lossless (drift + residual = original SBP to float precision).
- Caches per-trial windows with full trial plus context on each side (no trial truncation — the original code clipped 54% of trials).
- Builds chronological validation splits mirroring the test set difficulty distribution.
- Generates drift visualisation plots for each session.

**Usage:**
```bash
python prepare_data.py --data_root ./data --context_bins 64 --drift_window 15
```

**Key outputs:**
- `prepared/manifest.csv` — one row per trial with metadata and window geometry
- `prepared/splits.json` — train/val split definitions (chrono_tail, minimal_val, k-folds)
- `prepared/drift/<sid>_drift.npy` — per-bin drift estimate for each session
- `prepared/trials/<sid>_t<tid>.npz` — cached trial windows with residuals, kinematics, stats

**Parameters:**
- `--drift_window`: number of trials for smoothing (15 = average over ±7 trials)
- `--context_bins`: temporal context on each side of trial (64 = 1.28s at 50Hz)

### `cross_session_reconstruction.py` — Conditional Gaussian Model

The core reconstruction model. Implements the optimal linear predictor for Gaussian data using the conditional distribution formula with temporal augmentation.

**Theory:**

Given observed channels x_o and masked channels x_m from a joint Gaussian, the minimum mean squared error prediction is:

```
E[x_m | x_o] = μ_m + Σ_mo @ Σ_oo⁻¹ @ (x_o - μ_o)
```

The key insight is **temporal augmentation**: the feature vector at time t includes SBP from t-L to t+L (for lag L). At time t, 30 channels are masked — but at t-1, a different random set of 30 are masked. So a channel missing at t may be directly observed at t±1. With lag=5, the augmented vector is 1,100 dimensions and the CG jointly models all cross-time, cross-channel correlations.

**Cross-session covariance:**

Signal drift changes per-channel means and variances across sessions, but the correlation structure (which channels covary) is determined by electrode geometry and neural tuning, which are stable. By z-scoring each session independently and pooling covariances across all 226 training sessions, we get a robust estimate of the common correlation structure. This global covariance is blended with session-specific covariance at test time.

**Usage:**
```bash
# Build global covariance (run once, use lag=10 for max flexibility)
python cross_session_reconstruction.py --data_root ./data \
    --mode build_global_cov --lag 10 --use_kin

# Single submission
python cross_session_reconstruction.py --data_root ./data --mode submit \
    --lag 5 --cov_reg 0.01 --use_kin --blend_alpha 0.5 \
    --global_cov_path ./data/global_cov.npy

# Tune hyperparameters
python cross_session_reconstruction.py --data_root ./data --mode tune \
    --global_cov_path ./data/global_cov.npy
```

**Key parameters:**
- `--lag`: temporal context (1-10). Higher = more information but larger covariance matrix. Lag 5 is a good default.
- `--cov_reg`: Tikhonov regularisation on Σ_oo (0.005-0.05). Prevents numerical instability.
- `--blend_alpha`: weight for global vs session-specific covariance (0=session only, 1=global only).
- `--use_kin`: include kinematics in the feature vector.
- `--use_template`: subtract kinematics ridge prediction before fitting covariance.

**Implementation details:**
- Uses the precision matrix formulation for speed: `E[x_u | x_o] = μ_u - P_uu⁻¹ @ P_uo @ (x_o - μ_o)`, where P = Σ⁻¹. Inverting the ~90×90 P_uu is ~15× faster than solving the ~470×470 Σ_oo system.
- Cholesky factorisation for numerical stability.
- Handles the three-way partition (target/observed/nuisance at other lags) correctly.

### `masked_autoencoder_v4.py` — Transformer MAE

A transformer-based masked autoencoder that operates on drift-subtracted residuals with session conditioning.

**Architecture:**
- **ChannelProjection**: per-channel learned embeddings (96 channels → d_ch dims each, then merged)
- **SessionConditioner**: projects session-level mu/sigma (192 dims) → d_model bias vector added at every time step. Tells the model the amplitude profile of the current session.
- **TemporalConvStem**: depthwise-separable 1D convolutions (kernel=11) capturing local temporal patterns before attention.
- **Transformer with ALiBi**: self-attention across time bins with relative positional bias (no learned position embeddings). Different heads attend at different temporal scales.
- **Stochastic depth**: randomly drops transformer layers during training for regularisation.

**Data pipeline:**
- Reads from `prepare_data.py` cache (drift-subtracted, z-scored residuals)
- Variable-length windows (no trial truncation), padded per-batch
- Dynamic masking matching test distribution (25-35 channels per bin)
- Augmentation: Gaussian noise, gain jitter, extra channel dropout

**Inference:**
1. Load test session + pre-computed drift
2. Subtract drift → residual
3. Z-score from observed bins
4. Run MAE on each masked block with temporal context
5. Un-z-score → add drift back
6. Observed entries are never modified

**Usage:**
```bash
python masked_autoencoder_v4.py --data_root ./data --mode train \
    --split minimal_val --device cuda --epochs 150 \
    --d_model 256 --n_layers 6 --checkpoint mae_v4.pt

python masked_autoencoder_v4.py --data_root ./data --mode eval \
    --checkpoint mae_v4.pt --device cuda
```

### `ensemble_submit_v2.py` — Ensemble Submission

Blends predictions from multiple CG configurations and an optional MAE into a single submission.

**CG configurations (12 models):**

| Config | Lag | Reg | Kin | Template | Rationale |
|--------|-----|-----|-----|----------|-----------|
| L1-kin | 1 | 0.01 | Yes | No | Baseline, spatial-only |
| L2-kin | 2 | 0.01 | Yes | No | Short temporal context |
| L3-kin | 3 | 0.01 | Yes | No | Medium temporal context |
| L5-kin | 5 | 0.01 | Yes | No | Long temporal context |
| L8-kin | 8 | 0.01 | Yes | No | Very long context |
| L3-kin-loreg | 3 | 0.005 | Yes | No | Less regularisation |
| L5-kin-loreg | 5 | 0.005 | Yes | No | Less regularisation |
| L5-kin-hireg | 5 | 0.02 | Yes | No | More regularisation |
| L3-nokin | 3 | 0.01 | No | No | Without kinematics |
| L5-nokin | 5 | 0.01 | No | No | Without kinematics |
| L3-kin-tmpl | 3 | 0.01 | Yes | Yes | Template subtraction |
| L5-kin-tmpl | 5 | 0.01 | Yes | Yes | Template subtraction |

**Adaptive blend alpha:**

Instead of a fixed blend weight between global and session-specific covariance, alpha adapts per test session based on `days_from_nearest_train`:
- Easy sessions (0-2 days): alpha ≈ 0.2 → trusts session-specific covariance
- Hard sessions (300 days): alpha ≈ 0.7 → trusts global correlation structure

**Post-processing:**
- Clips predictions to non-negative (SBP is power)
- Clips outliers to 3× per-channel observed maximum
- Observed entries are preserved exactly

**Usage:**
```bash
# Evaluate CG ensemble
python ensemble_submit_v2.py --data_root ./data --mode eval \
    --global_cov_path ./data/global_cov.npy

# Tune (find best configs and weights)
python ensemble_submit_v2.py --data_root ./data --mode tune \
    --global_cov_path ./data/global_cov.npy

# Submit CG-only
python ensemble_submit_v2.py --data_root ./data --mode submit \
    --global_cov_path ./data/global_cov.npy

# Submit CG + MAE
python ensemble_submit_v2.py --data_root ./data --mode submit \
    --global_cov_path ./data/global_cov.npy \
    --mae_checkpoint mae_v4.pt --mae_weight 0.15 --device cuda
```

### `setup_final_training.py` — Pipeline Setup

Adds `minimal_val` and `all_train` splits to `splits.json` and prints the recommended end-to-end training and submission pipeline.

```bash
python setup_final_training.py --data_root ./data
```

### `dfine_sbp.py` — DFINE (Experimental)

DFINE (Dynamical Flexible Inference for Nonlinear Embeddings) wraps a linear dynamical system inside nonlinear encoder/decoder networks. The encoder maps 96 channels to a low-dimensional manifold, linear dynamics evolve in latent space (enabling Kalman smoothing with missing observations), and the decoder maps back.

This was implemented as a research exploration to test whether nonlinear structure exists beyond the CG's linear predictions. Results showed NMSE of 0.81 — worse than the CG — confirming that the reconstruction task is fundamentally linear. The DFINE's Kalman smoother operates per-time-bin without the CG's temporal augmentation advantage, and the latent space doesn't capture nonlinear relationships that would help reconstruction.

### `visualizer.py` — Visualisation Pipeline

Generates session overviews, test masking structure, reconstruction quality, and drift analysis plots.

```bash
python visualizer.py --data_root ./data --mode all
python visualizer.py --data_root ./data --mode drift
python visualizer.py --data_root ./data --mode reconstruction --session S001
```

## Key Findings

**The reconstruction task is fundamentally linear.** Inter-channel correlations are moderate (mean r ≈ 0.15, with 66 observed channels the linear R² from spatial context alone is ~0.23). Nonlinear models (MLP, transformer MAE, DFINE) do not find additional predictable signal beyond what the CG captures. The CG residuals have negative R² when modeled by either linear or nonlinear methods — the residual is irreducible noise.

**Temporal context matters more than spatial context.** The CG's temporal augmentation (lag 5 = ±5 bins) is its key advantage over per-bin models. A channel masked at time t is observed at neighboring time bins (different random mask per bin), providing direct information.

**Drift is amplitude-based, not spatial.** Mean SBP drops ~42% over 1,200 days due to electrode impedance and tissue encapsulation, but the spatial correlation structure (which channels covary) is stable. This is why the global correlation covariance pooled across sessions works well.

**NMSE difficulty is session-specific, not monotonically related to drift.** The correlation between session day and NMSE is ~0.03. Some early sessions are hard (S025, day 208, NMSE 0.81) and some late sessions are easy (S214, day 837, NMSE 0.53).

**Ensemble diversity helps modestly.** Even highly correlated CG variants (same model, different hyperparameters) give ~0.002 NMSE improvement when ensembled. Adding the MAE (different inductive biases) provides slightly more diversity.

## End-to-End Pipeline

```bash
# 1. Preprocess and cache data
python prepare_data.py --data_root ./data

# 2. Build global covariance at high lag
python cross_session_reconstruction.py --data_root ./data \
    --mode build_global_cov --lag 10 --use_kin

# 3. Add training splits
python setup_final_training.py --data_root ./data

# 4. (Optional) Train MAE
python masked_autoencoder_v4.py --data_root ./data --mode train \
    --split minimal_val --device cuda --epochs 150 \
    --checkpoint mae_v4.pt

# 5. Evaluate ensemble
python ensemble_submit_v2.py --data_root ./data --mode eval \
    --global_cov_path ./data/global_cov.npy

# 6. Generate submission
python ensemble_submit_v2.py --data_root ./data --mode submit \
    --global_cov_path ./data/global_cov.npy \
    --out_csv submission.csv
```