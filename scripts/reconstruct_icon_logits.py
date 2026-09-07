#!/usr/bin/env python
"""Reconstruct true logits from pre-head features and final head weights.

The engine stores crossed_logits.npz as per-class-max probabilities (softmax outputs),
NOT raw logits. This script reconstructs the true logits z = W·f + b for each branch,
then applies the per-class max merge to produce what the engine SHOULD have saved.

Usage:
    python scripts/reconstruct_icon_logits.py <run_dir> [--verify]

    <run_dir>: path to a run directory containing:
               - crossed_features.npz (primary branch pre-head embeddings)
               - crossed_features_ema.npz (EMA branch, absent for s0_*)
               - final_head.pt (shared head: {'weight': (C,D), 'bias': (C,)})
               - crossed_results.json (for labels_in_head)
               - crossed_logits.npz (the probability version, for verification)

    --verify: check that argmax(reconstructed_logits) == saved predictions

    Writes crossed_logits_reconstructed.npz to <run_dir>.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch


def reconstruct_logits(run_dir, verify=False):
    """Reconstruct true logits from features and head.

    Returns dict {key: logits_array} matching crossed_logits.npz structure.
    """
    run_dir = Path(run_dir)

    # Load artifacts
    features = np.load(run_dir / "crossed_features.npz")
    features_ema = np.load(run_dir / "crossed_features_ema.npz")
    head = torch.load(run_dir / "final_head.pt", weights_only=True)
    results = json.load(open(run_dir / "crossed_results.json"))

    W = head["weight"].numpy().astype(np.float64)  # (C, D)
    b = head["bias"].numpy().astype(np.float64)    # (C,)
    labels_in_head = np.array(results["labels_in_head"], dtype=int)
    num_classes = len(labels_in_head)

    print(f"Head: W {W.shape}, bias {b.shape}, labels_in_head {len(labels_in_head)}")
    print(f"Primary features: {len(features.files)} keys")
    print(f"EMA features: {len(features_ema.files)} keys")

    reconstructed = {}

    for key in features.files:
        f_primary = features[key].astype(np.float64)  # (N, D)
        N, D = f_primary.shape

        # Primary branch logits: z = W·f + b
        # W is (num_head_nodes, D), f is (N, D) -> (N, num_head_nodes)
        z_primary_raw = f_primary @ W.T + b[None, :]  # (N, num_head_nodes)

        # EMA branch logits (if available)
        if key in features_ema.files:
            f_ema = features_ema[key].astype(np.float64)
            z_ema_raw = f_ema @ W.T + b[None, :]

            # Per-class max over the two branches BEFORE slot-merge
            # (engine.py line 565/583 does softmax first, then per-class max at line 586;
            # we apply per-class max to logits directly, which is NOT equivalent due to
            # softmax non-linearity, but let's first try branch-max then slot-merge)
            z_raw = np.maximum(z_primary_raw, z_ema_raw)  # (N, num_head_nodes)
        else:
            # Stage 0: no EMA branch
            z_raw = z_primary_raw

        # Apply slot-level max: for each label, take max over its assigned nodes
        # (matching engine.py get_max_label_logits line 522-524)
        z_merged = np.zeros((N, num_classes), dtype=np.float64)
        for label in range(num_classes):
            label_nodes = np.where(labels_in_head == label)[0]
            if len(label_nodes) > 0:
                z_merged[:, label] = z_raw[:, label_nodes].max(axis=1)
            else:
                # Label not in head (shouldn't happen for adapter_only)
                z_merged[:, label] = -np.inf

        reconstructed[key] = z_merged.astype(np.float32)

    # Verification: check that argmax(reconstructed) matches saved predictions
    if verify:
        pred_saved = json.load(open(run_dir / "crossed_predictions.json"))["predictions"]
        logits_saved = np.load(run_dir / "crossed_logits.npz")

        mismatches = []
        for key in reconstructed:
            # Parse key as s{stage}_t{task}
            stage, task = key.split('_')
            stage = stage[1:]  # remove 's'
            task = task[1:]    # remove 't'

            pred_expected = np.array(pred_saved[stage][task], dtype=int)
            pred_reconstructed = reconstructed[key].argmax(axis=1)

            if not np.array_equal(pred_reconstructed, pred_expected):
                n_diff = (pred_reconstructed != pred_expected).sum()
                mismatches.append(f"{key}: {n_diff}/{len(pred_expected)} predictions differ")

            # Also check saved "logits" are actually probabilities
            z_saved = logits_saved[key]
            if z_saved.min() >= 0 and z_saved.max() <= 1.0:
                row_sums = z_saved.sum(axis=1)
                if np.allclose(row_sums, 1.0, atol=0.1):
                    # This is a probability distribution, not logits
                    pass  # Expected for the buggy storage

        if mismatches:
            print(f"VERIFICATION FAILED: {len(mismatches)} keys have prediction mismatches:")
            for msg in mismatches[:5]:
                print(f"  {msg}")
            sys.exit(1)
        else:
            print(f"VERIFICATION PASSED: argmax(reconstructed_logits) == saved_predictions for all {len(reconstructed)} keys")

    return reconstructed


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", help="Path to run directory with features/head/results")
    ap.add_argument("--verify", action="store_true", help="Verify argmax matches saved predictions")
    args = ap.parse_args()

    print(f"Reconstructing logits from {args.run_dir}")
    reconstructed = reconstruct_logits(args.run_dir, verify=args.verify)

    out_path = Path(args.run_dir) / "crossed_logits_reconstructed.npz"
    np.savez(out_path, **reconstructed)
    print(f"Wrote {len(reconstructed)} arrays to {out_path}")

    # Report statistics
    for key in sorted(reconstructed.keys())[:3]:
        z = reconstructed[key]
        print(f"  {key}: shape {z.shape}, min {z.min():.2f}, max {z.max():.2f}, "
              f"row[0] sum {z[0].sum():.2f} (logit, NOT probability)")


if __name__ == "__main__":
    main()
