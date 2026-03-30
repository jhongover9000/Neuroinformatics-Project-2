"""
Improved CG Ensemble + MAE
=============================================================

Combines the Conditional Gaussian (and NN refinement) with the Masked Autoencoder
to get the middle ground between the two (each informing different aspects of the data).

The code for the components are separate, this is mainly used to blend the two outputs together
when generating a submission.

"""

import argparse
import sys
import time
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.resolve()))
from cross_session_reconstruction import (
    TemporalCondGaussian, load_test_session, load_train_session,
    make_synthetic_test, eval_nmse, extract_subcov_for_lag
)

HAS_MAE = False
try:
    import torch
    HAS_MAE = True
except ImportError:
    pass


# =============================================================================
# 1)  Expanded CG configs with higher lags and template variants
# =============================================================================

def get_cg_configs(global_cov_lag=None):
    """
    Diverse CG configurations. Higher lags give the CG access to more
    temporal context — a channel masked at t may be observed at t±k.

    Only includes configs whose lag fits within the global_cov_lag.
    """
    all_configs = [
        # Core configs at different lags
        {"lag": 1, "cov_reg": 0.01,  "use_kin": True,  "use_template": False, "name": "L1-kin"},
        {"lag": 2, "cov_reg": 0.01,  "use_kin": True,  "use_template": False, "name": "L2-kin"},
        {"lag": 3, "cov_reg": 0.01,  "use_kin": True,  "use_template": False, "name": "L3-kin"},
        {"lag": 5, "cov_reg": 0.01,  "use_kin": True,  "use_template": False, "name": "L5-kin"},
        {"lag": 8, "cov_reg": 0.01,  "use_kin": True,  "use_template": False, "name": "L8-kin"},

        # Regularisation variants at the best lag
        {"lag": 3, "cov_reg": 0.005, "use_kin": True,  "use_template": False, "name": "L3-kin-loreg"},
        {"lag": 5, "cov_reg": 0.005, "use_kin": True,  "use_template": False, "name": "L5-kin-loreg"},
        {"lag": 5, "cov_reg": 0.02,  "use_kin": True,  "use_template": False, "name": "L5-kin-hireg"},

        # Without kinematics (different inductive bias)
        {"lag": 3, "cov_reg": 0.01,  "use_kin": False, "use_template": False, "name": "L3-nokin"},
        {"lag": 5, "cov_reg": 0.01,  "use_kin": False, "use_template": False, "name": "L5-nokin"},

        # Template variants (subtract kinematics prediction first)
        {"lag": 3, "cov_reg": 0.01,  "use_kin": True,  "use_template": True,  "name": "L3-kin-tmpl"},
        {"lag": 5, "cov_reg": 0.01,  "use_kin": True,  "use_template": True,  "name": "L5-kin-tmpl"},
    ]

    # Filter to configs that fit within the global_cov_lag
    if global_cov_lag is not None:
        all_configs = [c for c in all_configs if c["lag"] <= global_cov_lag]

    return all_configs


# =============================================================================
# 2)  Adaptive blend alpha
# =============================================================================

def compute_adaptive_alpha(days_from_nearest, min_alpha=0.2, max_alpha=0.85,
                           scale=300.0):
    """
    Adaptive blend weight based on temporal distance to nearest training session.

    Near sessions (0-2 days): low alpha → trust session-specific covariance
    Far sessions (200+ days): high alpha → trust global correlation structure

    Uses a sigmoid-like curve: alpha = min + (max - min) * (1 - exp(-d/scale))
    """
    if days_from_nearest is None or np.isnan(days_from_nearest):
        return (min_alpha + max_alpha) / 2  # default to midpoint

    d = max(0, float(days_from_nearest))
    alpha = min_alpha + (max_alpha - min_alpha) * (1.0 - np.exp(-d / scale))
    return float(np.clip(alpha, min_alpha, max_alpha))


# =============================================================================
# 3)  CG prediction with all improvements
# =============================================================================

def predict_cg_session(sbp_masked, mask, kin, starts, ends, config,
                       global_cov=None, global_cov_lag=None, blend_alpha=0.5):
    """Run one CG config on a session."""
    ctx_idx = np.where(~mask.any(axis=1))[0]

    gcov = global_cov
    gcov_lag = global_cov_lag
    if gcov is not None and gcov_lag is not None and config["lag"] != gcov_lag:
        if config["lag"] <= gcov_lag:
            gcov = extract_subcov_for_lag(
                gcov, gcov_lag, config["lag"], use_kin=config["use_kin"]
            )
            gcov_lag = config["lag"]
        else:
            gcov = None
            gcov_lag = None

    model = TemporalCondGaussian(
        lag=config["lag"],
        cov_reg=config["cov_reg"],
        use_kin=config["use_kin"],
        use_template=config.get("use_template", False),
        global_cov=gcov,
        global_cov_lag=gcov_lag,
        blend_alpha=blend_alpha if gcov is not None else 0.0,
    )
    model.fit(sbp_masked, kin, ctx_idx, mask=mask)
    return model.predict(sbp_masked, mask, kin)


def ensemble_predictions(predictions, weights=None):
    """Blend predictions with weights."""
    n = len(predictions)
    if weights is None:
        weights = [1.0 / n] * n
    else:
        total = sum(weights)
        weights = [w / total for w in weights]
    result = np.zeros_like(predictions[0])
    for pred, w in zip(predictions, weights):
        result += w * pred
    return result


def clip_predictions(pred, sbp_masked, mask):
    """
    Post-process predictions:
    1. Clip to non-negative (SBP is power, can't be negative)
    2. Clip extreme outliers to per-channel observed range
    """
    result = pred.copy()

    # Clip negative
    result = np.maximum(result, 0.0)

    # Per-channel: clip to [0, 3 * max_observed] to catch outliers
    unmasked = ~mask.any(axis=1)
    if unmasked.any():
        ch_max = sbp_masked[unmasked].max(axis=0)
        ch_min = sbp_masked[unmasked].min(axis=0)
        for ch in range(96):
            upper = ch_max[ch] * 3.0
            lower = max(0, ch_min[ch] * 0.1)
            result[:, ch] = np.clip(result[:, ch], lower, upper)

    # Observed entries must stay exactly as input
    result[~mask] = sbp_masked[~mask]

    return result


# =============================================================================
# 4)  MAE prediction (optional, reused from v1)
# =============================================================================

def predict_mae_session(model, data_root, sid, device="cpu", max_window=512):
    try:
        from masked_autoencoder import predict_session as pred_fn
        return pred_fn(model, data_root, sid, device=device,
                      max_window=max_window)
    except ImportError:
        raise ImportError("No MAE predict_session found")


# =============================================================================
# 5)  Submission
# =============================================================================

def build_ensemble_submission(
    data_root, out_csv,
    cg_configs=None,
    mae_model=None, mae_weight=0.0, mae_device="cpu", mae_max_window=512,
    global_cov=None, global_cov_lag=None,
    adaptive_alpha=True, fixed_alpha=0.5,
    clip=True,
):
    data_root = Path(data_root)
    meta = pd.read_csv(data_root / "metadata.csv")
    test_ids = meta.loc[meta["split"] == "test", "session_id"].tolist()
    test_mask_df = pd.read_csv(data_root / "test_mask.csv")
    sub = pd.read_csv(data_root / "sample_submission.csv")
    preds = np.zeros(len(sub), dtype=np.float32)

    # Build days-from-nearest lookup
    days_lookup = {}
    if "days_from_nearest_train" in meta.columns:
        for _, row in meta[meta["split"] == "test"].iterrows():
            days_lookup[row["session_id"]] = row["days_from_nearest_train"]

    if cg_configs is None:
        cg_configs = get_cg_configs(global_cov_lag)

    for sid in test_ids:
        t0 = time.time()
        rows = np.where(test_mask_df["session_id"].values == sid)[0]
        if len(rows) == 0:
            continue

        sbp_m, mask, kin, starts, ends = load_test_session(data_root, sid)

        # Adaptive blend alpha
        if adaptive_alpha and sid in days_lookup:
            alpha = compute_adaptive_alpha(days_lookup[sid])
        else:
            alpha = fixed_alpha

        session_preds = []
        for config in cg_configs:
            try:
                pred = predict_cg_session(
                    sbp_m, mask, kin, starts, ends, config,
                    global_cov=global_cov, global_cov_lag=global_cov_lag,
                    blend_alpha=alpha,
                )
                session_preds.append(pred)
            except Exception as e:
                print(f"  [WARN] {sid} {config['name']}: {e}")

        # MAE prediction
        if mae_model is not None:
            try:
                pred_mae = predict_mae_session(
                    mae_model, data_root, sid,
                    device=mae_device, max_window=mae_max_window,
                )
                session_preds.append(pred_mae)
            except Exception as e:
                print(f"  [WARN] {sid} MAE: {e}")

        # Build weights: equal for CG configs, separate weight for MAE
        n_cg = len(cg_configs)
        n_mae = 1 if (mae_model is not None and
                      len(session_preds) > n_cg) else 0

        if n_mae > 0 and mae_weight > 0:
            cg_total = 1.0 - mae_weight
            weights = [cg_total / max(n_cg, 1)] * n_cg + [mae_weight]
        else:
            weights = [1.0 / len(session_preds)] * len(session_preds)

        ensemble = ensemble_predictions(session_preds, weights)

        # Clip predictions
        if clip:
            ensemble = clip_predictions(ensemble, sbp_m, mask)

        tb = test_mask_df.loc[rows, "time_bin"].values.astype(int)
        ch = test_mask_df.loc[rows, "channel"].values.astype(int)
        preds[rows] = ensemble[tb, ch].astype(np.float32)

        elapsed = time.time() - t0
        difficulty = meta.loc[meta["session_id"] == sid, "difficulty"].values
        diff_str = f" [{difficulty[0]}]" if len(difficulty) > 0 else ""
        print(f"  [OK] {sid}{diff_str}: {len(session_preds)} models, "
              f"alpha={alpha:.2f} ({elapsed:.1f}s)")

    sub["predicted_sbp"] = preds
    sub.to_csv(out_csv, index=False)
    print(f"\n[DONE] Wrote {out_csv} ({len(cg_configs)} CG + "
          f"{'MAE' if mae_model else 'no MAE'})")


# =============================================================================
# 6)  Evaluation
# =============================================================================

def evaluate_ensemble(
    data_root, session_ids,
    cg_configs=None,
    mae_model=None, mae_weight=0.0, mae_device="cpu", mae_max_window=512,
    global_cov=None, global_cov_lag=None,
    adaptive_alpha=True, fixed_alpha=0.5,
    clip=True,
    seed=42, verbose=True,
):
    data_root = Path(data_root)
    meta = pd.read_csv(data_root / "metadata.csv")

    days_lookup = {}
    if "days_from_nearest_train" in meta.columns:
        for _, row in meta.iterrows():
            days_lookup[row["session_id"]] = row.get("days_from_nearest_train", 0)

    if cg_configs is None:
        cg_configs = get_cg_configs(global_cov_lag)

    # Track individual model scores for analysis
    model_scores = {c["name"]: [] for c in cg_configs}
    if mae_model is not None:
        model_scores["MAE"] = []
    ensemble_scores = []

    for sid in session_ids:
        try:
            sbp, kin, starts, ends = load_train_session(data_root, sid)
        except FileNotFoundError:
            continue

        sbp_masked, mask, ctx_idx = make_synthetic_test(
            sbp, kin, starts, ends, seed=seed
        )

        # Adaptive alpha (use 0 for train sessions since they're "self")
        alpha = fixed_alpha
        if adaptive_alpha and sid in days_lookup:
            d = days_lookup.get(sid, 0)
            if d is not None and not np.isnan(d):
                alpha = compute_adaptive_alpha(d)

        session_preds = []
        for config in cg_configs:
            try:
                pred = predict_cg_session(
                    sbp_masked, mask, kin, starts, ends, config,
                    global_cov=global_cov, global_cov_lag=global_cov_lag,
                    blend_alpha=alpha,
                )
                session_preds.append(pred)
                nmse = eval_nmse(pred, sbp, mask)
                model_scores[config["name"]].append(nmse)
            except Exception as e:
                session_preds.append(None)
                if verbose:
                    print(f"  [WARN] {sid} {config['name']}: {e}")

        # MAE
        if mae_model is not None:
            try:
                # For eval on train sessions, need to handle the MAE inference
                # Since we have sbp_masked and mask, use the raw approach
                from masked_autoencoder import predict_session
                pred_mae = predict_session(mae_model, data_root, sid,
                                          device=mae_device,
                                          max_window=mae_max_window)
                session_preds.append(pred_mae)
                model_scores["MAE"].append(eval_nmse(pred_mae, sbp, mask))
            except Exception:
                session_preds.append(None)

        # Ensemble
        valid_preds = [p for p in session_preds if p is not None]
        n_cg_valid = sum(1 for p in session_preds[:len(cg_configs)]
                         if p is not None)
        n_mae_valid = len(valid_preds) - n_cg_valid

        if n_mae_valid > 0 and mae_weight > 0:
            cg_w = (1.0 - mae_weight) / max(n_cg_valid, 1)
            weights = []
            for p in session_preds[:len(cg_configs)]:
                weights.append(cg_w if p is not None else 0)
            for p in session_preds[len(cg_configs):]:
                weights.append(mae_weight if p is not None else 0)
            weights = [w for w, p in zip(weights, session_preds) if p is not None]
        else:
            weights = None

        if valid_preds:
            ens = ensemble_predictions(valid_preds, weights)
            if clip:
                ens = clip_predictions(ens, sbp_masked, mask)
            ens_nmse = eval_nmse(ens, sbp, mask)
            ensemble_scores.append(ens_nmse)
            if verbose:
                print(f"  {sid}: ensemble={ens_nmse:.4f} "
                      f"(alpha={alpha:.2f}, {len(valid_preds)} models)")

    # Summary
    print(f"\n{'='*50}")
    print(f"Individual model scores:")
    for name, scores in sorted(model_scores.items(),
                                key=lambda x: np.mean(x[1]) if x[1] else 99):
        if scores:
            print(f"  {name:20s}: {np.mean(scores):.4f} ± {np.std(scores):.4f}")
    print(f"\n  Ensemble ({len(cg_configs)} CG"
          f"{' + MAE' if mae_model else ''}): "
          f"{np.mean(ensemble_scores):.4f} ± {np.std(ensemble_scores):.4f}")
    print(f"{'='*50}")

    return ensemble_scores


# =============================================================================
# 7)  Weight tuning
# =============================================================================

def tune_weights(
    data_root, session_ids,
    cg_configs=None,
    global_cov=None, global_cov_lag=None,
    seed=42, verbose=True,
):
    """
    Evaluate each CG config individually and find the best subset/weighting.
    Tests: individual models, equal-weight ensemble, and inverse-NMSE weighting.
    """
    data_root = Path(data_root)
    if cg_configs is None:
        cg_configs = get_cg_configs(global_cov_lag)

    # Collect all predictions
    all_data = []
    for sid in session_ids:
        try:
            sbp, kin, starts, ends = load_train_session(data_root, sid)
        except FileNotFoundError:
            continue

        sbp_masked, mask, ctx_idx = make_synthetic_test(
            sbp, kin, starts, ends, seed=seed
        )

        preds = {}
        for config in cg_configs:
            try:
                pred = predict_cg_session(
                    sbp_masked, mask, kin, starts, ends, config,
                    global_cov=global_cov, global_cov_lag=global_cov_lag,
                    blend_alpha=0.5,
                )
                preds[config["name"]] = pred
            except Exception:
                pass

        all_data.append({"sid": sid, "sbp": sbp, "mask": mask, "preds": preds})

    # Score each individual model
    model_names = [c["name"] for c in cg_configs]
    model_nmses = {name: [] for name in model_names}
    for sd in all_data:
        for name in model_names:
            if name in sd["preds"]:
                model_nmses[name].append(eval_nmse(sd["preds"][name],
                                                    sd["sbp"], sd["mask"]))

    print("Individual model scores:")
    for name in sorted(model_nmses, key=lambda n: np.mean(model_nmses[n])
                       if model_nmses[n] else 99):
        if model_nmses[name]:
            print(f"  {name:20s}: {np.mean(model_nmses[name]):.4f}")

    # Equal-weight ensemble of all
    print(f"\nEnsemble variants:")
    for subset_desc, subset_names in [
        ("All configs", model_names),
        ("Lag 3+5+8", [n for n in model_names if any(
            n.startswith(f"L{l}") for l in [3, 5, 8])]),
        ("Lag 5 variants", [n for n in model_names if n.startswith("L5")]),
        ("Top 5 (by individual)", sorted(model_nmses,
            key=lambda n: np.mean(model_nmses[n])
            if model_nmses[n] else 99)[:5]),
    ]:
        scores = []
        for sd in all_data:
            valid = [sd["preds"][n] for n in subset_names
                     if n in sd["preds"]]
            if valid:
                ens = ensemble_predictions(valid)
                scores.append(eval_nmse(ens, sd["sbp"], sd["mask"]))
        if scores:
            print(f"  {subset_desc:30s}: {np.mean(scores):.4f} "
                  f"({len(subset_names)} models)")

    # Test adaptive alpha
    print(f"\nAlpha variants (all configs):")
    for alpha in [0.0, 0.3, 0.5, 0.7, 0.9]:
        scores = []
        for sd in all_data:
            valid = []
            for config in cg_configs:
                if config["name"] in sd["preds"]:
                    # Rerun with this alpha
                    try:
                        sbp_masked = sd["sbp"].copy()
                        sbp_masked[sd["mask"]] = 0.0
                        pred = predict_cg_session(
                            sbp_masked, sd["mask"],
                            np.zeros((sd["sbp"].shape[0], 4)),  # dummy kin
                            np.array([0]), np.array([sd["sbp"].shape[0]]),
                            config,
                            global_cov=global_cov,
                            global_cov_lag=global_cov_lag,
                            blend_alpha=alpha,
                        )
                        valid.append(pred)
                    except Exception:
                        valid.append(sd["preds"][config["name"]])
            if valid:
                ens = ensemble_predictions(valid)
                scores.append(eval_nmse(ens, sd["sbp"], sd["mask"]))
        if scores:
            print(f"  alpha={alpha:.1f}: {np.mean(scores):.4f}")


# =============================================================================
# 8)  CLI
# =============================================================================

def main():
    ap = argparse.ArgumentParser(description="Improved CG Ensemble v2")
    ap.add_argument("--data_root", type=str, default="./data")
    ap.add_argument("--mode", choices=["submit", "eval", "tune"],
                    default="submit")
    ap.add_argument("--out_csv", type=str, default="submission_ensemble_v2.csv")

    # CG settings
    ap.add_argument("--global_cov_path", type=str, default=None)
    ap.add_argument("--fixed_alpha", type=float, default=0.5)
    ap.add_argument("--adaptive_alpha", action="store_true", default=True)
    ap.add_argument("--no_adaptive_alpha", dest="adaptive_alpha",
                    action="store_false")
    ap.add_argument("--no_clip", dest="clip", action="store_false", default=True)

    # MAE settings
    ap.add_argument("--mae_checkpoint", type=str, default=None)
    ap.add_argument("--mae_weight", type=float, default=0.15)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--max_window", type=int, default=512)

    # Eval settings
    ap.add_argument("--n_eval_sessions", type=int, default=25)
    ap.add_argument("--seed", type=int, default=42)

    args = ap.parse_args()
    data_root = Path(args.data_root)

    # Load global covariance
    global_cov = None
    global_cov_lag = None
    if args.global_cov_path and Path(args.global_cov_path).exists():
        global_cov = np.load(args.global_cov_path)
        lag_path = Path(args.global_cov_path).with_suffix(".lag.npy")
        if lag_path.exists():
            global_cov_lag = int(np.load(lag_path))
        else:
            dim = global_cov.shape[0]
            if dim % 100 == 0:
                global_cov_lag = (dim // 100 - 1) // 2
            elif dim % 96 == 0:
                global_cov_lag = (dim // 96 - 1) // 2
        print(f"Global covariance: {global_cov.shape}, lag={global_cov_lag}")
    else:
        print("WARNING: No global covariance loaded. "
              "Build with: python cross_session_reconstruction.py "
              "--mode build_global_cov --lag 10 --use_kin")

    cg_configs = get_cg_configs(global_cov_lag)
    print(f"CG configs: {len(cg_configs)} models")
    for c in cg_configs:
        print(f"  {c['name']}")

    # Load MAE
    mae_model = None
    if args.mae_checkpoint and Path(args.mae_checkpoint).exists() and HAS_MAE:
        try:
            from masked_autoencoder import load_mae_v4
            mae_model, _ = load_mae_v4(args.mae_checkpoint, device=args.device)
            print(f"Loaded MAE v4 from {args.mae_checkpoint}")
        except (ImportError, KeyError):
            try:
                from masked_autoencoder import load_mae_v4
                mae_model, _ = load_mae_v4(args.mae_checkpoint,
                                            device=args.device)
                print(f"Loaded MAE v3 from {args.mae_checkpoint}")
            except ImportError:
                print("WARNING: Could not load MAE")

    meta = pd.read_csv(data_root / "metadata.csv")
    train_ids = meta.loc[meta["split"] == "train", "session_id"].tolist()

    if args.mode == "submit":
        build_ensemble_submission(
            data_root, Path(args.out_csv),
            cg_configs=cg_configs,
            mae_model=mae_model, mae_weight=args.mae_weight,
            mae_device=args.device, mae_max_window=args.max_window,
            global_cov=global_cov, global_cov_lag=global_cov_lag,
            adaptive_alpha=args.adaptive_alpha,
            fixed_alpha=args.fixed_alpha,
            clip=args.clip,
        )

    elif args.mode == "eval":
        rng = np.random.default_rng(99)
        n = min(args.n_eval_sessions, len(train_ids))
        eval_ids = list(rng.choice(train_ids, size=n, replace=False))

        evaluate_ensemble(
            data_root, eval_ids,
            cg_configs=cg_configs,
            mae_model=mae_model, mae_weight=args.mae_weight,
            mae_device=args.device, mae_max_window=args.max_window,
            global_cov=global_cov, global_cov_lag=global_cov_lag,
            adaptive_alpha=args.adaptive_alpha,
            fixed_alpha=args.fixed_alpha,
            clip=args.clip,
            seed=args.seed,
        )

    elif args.mode == "tune":
        rng = np.random.default_rng(99)
        n = min(args.n_eval_sessions, len(train_ids))
        eval_ids = list(rng.choice(train_ids, size=n, replace=False))

        tune_weights(
            data_root, eval_ids,
            cg_configs=cg_configs,
            global_cov=global_cov, global_cov_lag=global_cov_lag,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()