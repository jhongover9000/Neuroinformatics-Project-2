# Phase 2: Kinematic Decoding from Neural Activity

## Preface

We assumed that we were supposed to be writing a final report two days after the submission and 
didn't check all the instructions in the project brief, so here's the report in Markdown form.

3 stages in the final pipeline:
  Stage 1: Self-supervised pretraining (MAE) on ALL neural data (train + test SBP)
  Stage 2: Supervised fine-tuning with kinematic decoder head
  Stage 3: Test-time adaptation + inference → submission.csv

We used SSL because this came up in class and seemed like a good idea (especially building up from Phase 1's code). We combined the data from the previous phase to the data pool for the pretraining because we found that improved performance. We used LLMs for implementing the idea, as we weren't familar with transformers aside from the concept and how they work, as well as finding more ways to improve inference. Also used them to comment and document the code.
  
Key design decisions:
  - Per-session z-score normalization (for drift handling)
  - Velocity auxiliary loss (motor cortex encodes velocity; zero-anchored = drift-robust)
  - Channel dropout augmentation during training (matches test-time ~30% dropout)
  - Phase 1 data integration (extra sessions with full 96 channels + kinematics)
  - Session conditioning via (mu, sigma) statistics
  - ALiBi positional encoding (generalizes to variable sequence lengths)


## Transformer + Self-Supervised Pretraining Pipeline

This pipeline decodes finger positions (index and MRP) from 96-channel intracortical spiking band power (SBP) recordings, handling neural drift across hundreds of sessions spanning months to years.

The approach achieves R² ≈ 0.64+ on the Kaggle competition, compared to the provided baselines of 0.213 (GRU) and 0.448 (Transformer+SSL).

---

## Table of contents

1. [Problem overview](#problem-overview)
2. [Pipeline architecture](#pipeline-architecture)
3. [Stage 1: Self-supervised pretraining](#stage-1-self-supervised-pretraining-mae)
4. [Stage 2: Kinematic decoder fine-tuning](#stage-2-kinematic-decoder-fine-tuning)
5. [Stage 3: Inference and submission](#stage-3-inference-and-submission)
6. [Model architecture details](#model-architecture-details)
7. [Key design decisions](#key-design-decisions)
8. [Usage](#usage)
9. [Hyperparameter guide](#hyperparameter-guide)
10. [File structure](#file-structure)

---

## Problem overview

A non-human primate performs a finger-pressing task while 96 electrodes record spiking band power (SBP) from motor cortex at 50 Hz. The goal is to predict two continuous finger position variables (index finger and middle-ring-pinky group, each normalized to [0, 1]) from the neural recordings.

The core challenges are:

**Neural drift.** The statistical relationship between neural activity and behavior shifts over months. Mean SBP amplitude drops ~42% across the recording span. The train/test split is chronological — all test sessions are in the "future" relative to training.

**Channel dropout.** In each session, ~30% of channels (28 out of 96) are randomly zeroed out, simulating electrode degradation. The dropped channels differ per session.

**Cross-session generalization.** The model trains on 413 sessions and must generalize to 125 held-out test sessions it has never seen, each with a unique combination of drift profile and channel dropout pattern.

---

## Pipeline architecture

The pipeline operates in three sequential stages, each building on the previous:

```
Stage 1: SSL Pretraining          Stage 2: Fine-tuning           Stage 3: Inference
─────────────────────           ─────────────────────          ─────────────────────
ALL 538 sessions (SBP only)     413 train sessions (SBP+kin)   125 test sessions

    ┌─────────┐                     ┌─────────┐                   ┌─────────┐
    │ SBP in  │                     │ SBP in  │                   │ SBP in  │
    └────┬────┘                     └────┬────┘                   └────┬────┘
         │                               │                             │
    ┌────▼────┐                     ┌────▼────┐                   ┌────▼────┐
    │ Encoder │ ◄── trains ──       │ Encoder │ ◄── frozen/       │ Encoder │
    └────┬────┘                     └────┬────┘    low LR         └────┬────┘
         │                               │                             │
    ┌────▼────┐                     ┌────▼────┐                   ┌────▼────┐
    │SSL Head │ reconstruct         │Kin Head │ predict            │Kin Head │ predict
    │(discard)│ masked SBP          │(trains) │ pos + vel          │         │ positions
    └─────────┘                     └─────────┘                   └────┬────┘
                                                                       │
                                                                  ┌────▼────┐
                                                                  │Smoothing│
                                                                  └────┬────┘
                                                                       │
                                                                  submission.csv
```

---

## Stage 1: Self-supervised pretraining (MAE)

**Goal.** Learn general-purpose neural representations from unlabeled SBP data.

**Data.** All 538 sessions (413 train + 125 test). Using test session SBP is permitted because we never access test kinematics — the SSL objective is purely self-supervised.

**Objective.** Masked autoencoding: randomly mask ~9 additional channels beyond the existing ~28 dropped channels, then reconstruct the masked values from the observed ones. This teaches the encoder cross-channel correlations (electrode redundancy), temporal dynamics (how neural activity evolves), and robustness to varying channel dropout patterns.

**Why this works.** The 96-channel array has substantial redundancy — nearby electrodes record similar neural populations. By learning to predict masked channels from observed ones, the encoder discovers the low-dimensional structure of neural population activity. This structure is shared across sessions even as drift changes the raw amplitudes.

**Augmentation.** Each epoch applies random masking, Gaussian noise (σ=0.05), and gain jitter (σ=0.03), making the effective dataset essentially infinite. This is why SSL can run for 80-120 epochs without overfitting — the model never sees the same input twice.

**Convergence.** Typically converges by 80 epochs (≈164 effective passes through the data). Val loss continues to improve slowly through epoch 90-100, then plateaus. Going beyond 120 epochs shows no meaningful improvement.

---

## Stage 2: Kinematic decoder fine-tuning

**Goal.** Learn the mapping from neural representations to finger positions.

**Data.** 413 training sessions with paired SBP and kinematics. Optionally includes Phase 1 sessions (S-prefix) which provide additional supervised data with full 96-channel coverage.

**Architecture.** A kinematic head attaches on top of the frozen/pretrained encoder. It predicts two outputs:

- **Position head** (primary): predicts index_pos and mrp_pos via Sigmoid activation, bounded to [0, 1].
- **Velocity head** (auxiliary): predicts index_vel and mrp_vel, unbounded. The velocity loss provides additional gradient signal during training but velocity predictions are not used at inference.

**Staged unfreezing.** This is critical for preventing overfitting:

- **Epochs 0 to `ft_unfreeze_epoch` (default 15):** Encoder is completely frozen. Only the 334K-parameter kinematic head trains. This forces the head to learn from the general SSL representations rather than taking shortcuts through the encoder.
- **Epochs `ft_unfreeze_epoch` to end:** Encoder unfreezes at a very low learning rate (5e-6, compared to 3e-4 for the head during the frozen phase). The head's learning rate also reduces to 30% of its initial value. The encoder gently adapts around the already-converged head.

**Why staged unfreezing.** Without it, the 14.6M-parameter encoder memorizes training session patterns. In our experiments, unfreezing from epoch 0 produced a 4.6x train/val loss gap by epoch 36. With staged unfreezing, the gap stays below 2x because the encoder can only make small adjustments after the head has converged.

**Velocity auxiliary loss.** Motor cortex activity is more directly correlated with movement velocity than position. Velocity is also zero-mean, making it more drift-invariant than position (which has an arbitrary reference point per session). The auxiliary velocity loss (weighted at 0.3x the position loss) gives the model extra gradient signal about temporal dynamics without changing what the model ultimately predicts.

**Overfitting profile.** Val loss typically plateaus at epoch 15-20 (during frozen phase), may improve slightly after unfreezing, then stabilizes by epoch 35-40. Early stopping with patience=20 catches any degradation.

---

## Stage 3: Inference and submission

**Sliding window prediction.** The model processes the test session SBP in overlapping windows of `seq_len` bins, stepping by `seq_len - overlap`. Each bin typically appears in 2-4 windows at different positions. Predictions from overlapping windows are averaged, which reduces variance.

**Per-session z-score normalization.** At inference, each test session's SBP is independently z-scored across its active channels. This removes the gross amplitude drift (mean SBP drops ~42% over the recording span) and puts all sessions on a comparable scale. This single preprocessing step is the difference between R²=−4 (without) and R²>0 (with).

**Gaussian smoothing.** A 1D Gaussian blur (default σ=3 bins = 60ms) is applied to the final predicted position time series. This removes high-frequency jitter in the predictions. The true finger positions change only ~0.008 per bin on average (autocorrelation 0.997), so any bin-to-bin prediction change larger than ~0.02 is noise. The smoothing preserves real movements (which span 50-75 bins per trial) while removing prediction artifacts.

**Test-time adaptation (optional).** For each test session, a few steps of unsupervised SSL fine-tuning on that session's SBP can adapt the encoder to the session's specific drift profile before decoding. This is the NDT2 recipe from the FALCON benchmark. Enabled via `--tta_steps 10-20`.

---

## Model architecture details

### NeuralEncoder (~14.6M parameters at d_model=384, n_layers=8)

The shared backbone used by both the SSL and kinematic heads.

**Input projection.** Takes 192 input dimensions: 96 z-scored SBP channels concatenated with 96 binary inactive-channel indicators. The indicator tells the model which channels are dropped in this session, so it can ignore them rather than treating zeros as meaningful silence. Projects to `d_model` dimensions.

**Session conditioning.** Projects per-session statistics (mean and standard deviation across 96 channels, 192 dims total) into a `d_model`-sized bias vector added to every time step. This gives the model a "session fingerprint" — it knows the amplitude profile and per-channel variability, enabling adaptive decoding without explicit session labels.

**Temporal conv stem.** A depthwise-separable 1D convolution (kernel size 11) along the time axis before the Transformer layers. This provides an efficient inductive bias for local temporal patterns (SBP autocorrelation at lag-1 is 0.70), freeing the Transformer to focus on longer-range dependencies. Uses a residual connection.

**Transformer layers.** Standard pre-norm Transformer encoder blocks with ALiBi positional biases. Full (non-causal) self-attention — every time bin can attend to every other bin in the window, both past and future. This is critical because future neural activity (containing sensory feedback signals) is more informative about current position than past activity (which contains motor planning for future movements). Stochastic depth randomly drops layers during training (drop probability linearly increasing from 0 to 0.1 across layers).

**ALiBi positional encoding.** Instead of learned or sinusoidal position embeddings, ALiBi adds a linear distance penalty to attention scores. Each head gets a different slope, so some heads attend locally (steep penalty) and others globally (shallow penalty). Key advantages: generalizes to sequence lengths not seen during training, naturally makes attention decay with distance (appropriate temporal prior), and requires no learned positional parameters.

### SSLHead (~222K parameters)

A two-layer MLP that takes the encoder output concatenated with the raw SBP input (skip connection) and predicts 96 SBP channel values. Used only during Stage 1 and discarded afterward. Initialized with small weights (std=0.01) to start near zero prediction.

### KinematicHead (~334K parameters)

A shared representation refinement layer followed by two parallel prediction heads:

- **Position head:** MLP → Sigmoid. Outputs 2 values in [0, 1].
- **Velocity head:** MLP → Linear. Outputs 2 unbounded values.

Both heads receive the encoder output concatenated with the raw SBP input (skip connection), allowing the heads to use both the high-level Transformer representations and the low-level channel values.

---

## Key design decisions

### Per-session z-score normalization

The single most important preprocessing step. Without it, cross-session models fail entirely (R²≈−4). With it, even simple linear models achieve R²>0. Each session's active SBP channels are independently standardized to zero mean and unit variance. This removes the gross amplitude drift and puts all sessions on a comparable scale, letting the model focus on the relative patterns that encode movement.

### Bidirectional attention and sequence length

Our analysis showed that future neural context is substantially more informative than past context for position decoding. In a controlled linear model experiment with 21 total time lags, shifting from 0-future/20-past to 18-future/2-past improved R² from 0.30 to 0.47 (57% relative improvement).

The reason is neurophysiological: SBP contains a mixture of motor planning signals (preceding movement), execution signals (during movement), and sensory feedback signals (following movement). For position decoding, the feedback signals — which arrive in the SBP *after* the current time bin — directly encode where the finger just was. Since position barely changes between bins (autocorrelation 0.997), knowing where it was 100ms ago is nearly as good as knowing where it is now.

The Transformer uses full (non-causal) self-attention, so it naturally exploits both past and future context. Training with `seq_len=512` ensures the model learns bidirectional attention patterns across the full range of useful temporal context. The SBP autocorrelation drops below 0.1 by ~200ms, so 512 bins (10.24s) captures all meaningful neural information. Going beyond 512 provides negligible additional signal.

### Channel dropout augmentation

During training, sessions with full channel coverage (Phase 1 data) have ~28/96 channels randomly dropped to match the ~30% dropout in Phase 2 test data. Additional random channel dropout (0-7 extra channels) is applied as augmentation to all sessions. This ensures the model is robust to the specific dropout pattern it will encounter in each test session.

### Velocity as auxiliary training target

The velocity auxiliary loss (weighted at 0.3x position loss) provides three benefits: (1) motor cortex activity correlates more strongly with velocity than position, giving the model a stronger gradient signal; (2) velocity is zero-mean, making it more robust to per-session amplitude drift; (3) it acts as a form of temporal regularization, encouraging the model to learn smooth temporal dynamics rather than predicting each bin independently.

### Phase 1 data integration

Phase 1 sessions (S-prefix) come from the same subject and electrode array but with no channel dropout (all 96 channels active). Phase 1 train sessions (e.g., S003) have full SBP + kinematics. Phase 1 test sessions (e.g., S008) have SBP with small temporal masking blocks + full kinematics. Both are used as additional supervised training data with simulated channel dropout applied during training.

---

## Usage

### Data directory structure

```
data/
├── train/                    # Phase 2 training sessions
│   ├── D001_sbp.npy         #   (N, 96) float32 — SBP with ~28 channels zeroed
│   ├── D001_kinematics.npy  #   (N, 4) float32 — [idx_pos, mrp_pos, idx_vel, mrp_vel]
│   ├── D001_trial_info.npz  #   start_bins, end_bins, n_trials
│   └── ...
├── test/                     # Phase 2 test sessions (no kinematics)
│   ├── D188_sbp.npy
│   ├── D188_trial_info.npz
│   └── ...
├── phase1/                   # Optional: Phase 1 sessions
│   ├── S003_sbp.npy          #   Full 96 channels, no dropout
│   ├── S003_kinematics.npy
│   ├── S008_sbp_masked.npy   #   Phase 1 test (temporal masking)
│   ├── S008_mask.npy
│   ├── S008_kinematics.npy
│   └── ...
├── metadata.csv
└── sample_submission.csv
```

### Running the full pipeline

```bash
# All three stages sequentially
python phase2_transformer_pipeline.py --data_root ./data --stage all --device cuda \
    --d_model 384 --n_layers 8 --d_ff 1536 \
    --seq_len 512 --batch_size 24 \
    --ssl_epochs 80 --ssl_windows_per_session 100 \
    --ft_epochs 50 --ft_unfreeze_epoch 15 \
    --ft_encoder_lr 5e-6 --ft_head_lr 3e-4 \
    --ft_weight_decay 5e-4 \
    --kin_windows_per_session 300 \
    --smooth_sigma 3.0 --overlap 256 \
    --infer_window 0 --center_ratio 1.0
```

### Running stages independently

```bash
# Stage 1 only — saves ssl_encoder.pt
python phase2_transformer_pipeline.py --data_root ./data --stage pretrain --device cuda \
    --d_model 384 --n_layers 8 --d_ff 1536 \
    --seq_len 512 --batch_size 24 \
    --ssl_epochs 80

# Stage 2 only — loads ssl_encoder.pt, saves kinematic_decoder.pt
# IMPORTANT: architecture args must match Stage 1
python phase2_transformer_pipeline.py --data_root ./data --stage finetune --device cuda \
    --d_model 384 --n_layers 8 --d_ff 1536 \
    --seq_len 512 --batch_size 24 \
    --ssl_checkpoint ssl_encoder.pt \
    --ft_epochs 50 --ft_unfreeze_epoch 15

# Stage 3 only — loads kinematic_decoder.pt, writes submission CSV
python phase2_transformer_pipeline.py --data_root ./data --stage submit --device cuda \
    --d_model 384 --n_layers 8 --d_ff 1536 \
    --seq_len 512 \
    --decoder_checkpoint kinematic_decoder.pt \
    --smooth_sigma 3.0 --overlap 256
```

**Important:** Architecture arguments (`--d_model`, `--n_layers`, `--d_ff`, `--n_heads`) must be identical across all stages. They define the encoder's weight shapes and a mismatch causes a `RuntimeError` when loading checkpoints.

---

## Hyperparameter guide

### Architecture

| Parameter | Default | Recommended | Notes |
|-----------|---------|-------------|-------|
| `d_model` | 256 | 384 | Embedding dimension. 384 with 413 sessions performs well. |
| `n_heads` | 8 | 8 | Attention heads. 8 gives a good mix of local/global via ALiBi slopes. |
| `n_layers` | 6 | 8 | Transformer depth. 8 layers with stochastic depth 0.1. |
| `d_ff` | 1024 | 1536 | FFN hidden dimension. Typically 4× d_model. |
| `dropout` | 0.15 | 0.15 | Applied throughout the encoder. |
| `seq_len` | 256 | 512 | Training sequence length. 512 enables full bidirectional context. |

### SSL pretraining

| Parameter | Default | Recommended | Notes |
|-----------|---------|-------------|-------|
| `ssl_epochs` | 80 | 80-100 | Converges by ~80. Beyond 100 gives negligible gains. |
| `ssl_lr` | 3e-4 | 3e-4 | With cosine schedule + warmup. |
| `ssl_windows_per_session` | 100 | 100 | Random windows per session per epoch. |

### Fine-tuning

| Parameter | Default | Recommended | Notes |
|-----------|---------|-------------|-------|
| `ft_epochs` | 50 | 40-50 | Val loss plateaus by epoch 15-20 (frozen), stabilizes by 35-40. |
| `ft_unfreeze_epoch` | 15 | 15 | Epoch to unfreeze encoder. Match to where val loss plateaus in frozen phase. |
| `ft_encoder_lr` | 5e-6 | 1e-6 to 5e-6 | Very low. Higher values cause overfitting. |
| `ft_head_lr` | 3e-4 | 3e-4 | Standard LR for the kinematic head. |
| `ft_weight_decay` | 5e-4 | 5e-4 | Stronger than SSL (1e-4) to combat overfitting. |
| `vel_weight` | 0.3 | 0.3 | Velocity auxiliary loss weight. |

### Inference

| Parameter | Default | Recommended | Notes |
|-----------|---------|-------------|-------|
| `overlap` | 128 | 256 | Bins of overlap between windows. 256 gives ~3 predictions per bin. |
| `smooth_sigma` | 3.0 | 2.0-4.0 | Gaussian smoothing in bins. 3.0 = 60ms. |
| `tta_steps` | 0 | 0-15 | Test-time adaptation steps. 0 is safe; 10-15 may help on hard sessions. |
| `center_ratio` | 0.5 | 1.0 | Use 1.0 (uniform weighting). Center-weighting hurts with models not trained on longer windows. |

---

## File structure

```
phase2_transformer_pipeline.py    # Complete pipeline (this file)
ssl_encoder.pt                    # Stage 1 output: pretrained encoder weights + config
kinematic_decoder.pt              # Stage 2 output: encoder + kinematic head weights + config
submission_p2.csv                 # Stage 3 output: Kaggle submission file
README.md                        # This file
```

### Checkpoint contents

Both checkpoints store a `config` dict with the architecture parameters used during training. This can be used to verify that the correct arguments are passed when loading:

```python
ckpt = torch.load("ssl_encoder.pt")
print(ckpt['config'])
# {'d_model': 384, 'n_heads': 8, 'n_layers': 8, 'd_ff': 1536,
#  'dropout': 0.15, 'seq_len': 512, 'stochastic_depth': 0.1}
```

---

## References

- Ye et al., "Neural Data Transformer 2: Multi-context Pretraining for Neural Spiking Activity" (NeurIPS 2023) — foundation model approach to iBCI decoding with masked autoencoding pretraining
- Karpowicz et al., "FALCON: Few-shot Algorithms for Consistent Neural Decoding" (NeurIPS 2024) — benchmark for cross-session BCI decoding
- Press et al., "Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation" (ICLR 2021) — ALiBi positional encoding
- Wilson et al., "Measuring instability in chronic human intracortical neural recordings" (Communications Biology 2024) — neural drift characterization