#!/usr/bin/env python
"""Verification gate for the crossed-stream group-metric change.

Two independent checks, both read-only:

1. ``--check-internal <run_dir>``: for every config under ``run_dir`` verify
   that the per-record cells are complete, that their totals match the audit's
   eval counts, and that the per-eval-task accuracy re-derived from the cells
   equals ``accuracy_matrix[i][T]`` up to float rounding. This proves the new
   bookkeeping describes exactly the samples the original metric was computed on.

2. ``--compare <new_run_dir> <reference_run_dir>``: for every config present in
   both, verify the accuracy matrices (and node / CAST-batch counts) are
   bit-identical. In the gate the reference run is produced in the same session
   from a worktree of the pre-change commit with only ``engine.py`` differing
   (see scripts/test_icon_group_metrics.sh), so equality proves the change did
   not perturb training (no extra RNG consumption, no altered forward path) and
   that the pipeline is deterministic under the settings in main.py.

Exit status is non-zero on any failure.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def _load(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _configs(run_dir):
    run_dir = Path(run_dir)
    out = {}
    for sub in sorted(run_dir.iterdir()):
        if sub.is_dir() and (sub / "crossed_results.json").is_file():
            out[sub.name] = sub
    return out


def check_internal(run_dir):
    failures = []
    configs = _configs(run_dir)
    if not configs:
        return [f"{run_dir}: no configs with crossed_results.json"]
    for name, path in configs.items():
        results = _load(path / "crossed_results.json")
        audit = _load(path / "crossed_data_audit.json")
        matrix = np.array(results["accuracy_matrix"])
        num_tasks = len(matrix)
        records = results.get("group_records")
        summary = results.get("group_summary")
        if not records or not summary:
            failures.append(f"{name}: group_records/group_summary missing")
            continue
        eval_counts = {t["task_id"]: t["eval_count"] for t in audit["tasks"]}
        eval_roles = {t["task_id"]: t["eval_role_counts"] for t in audit["tasks"]}
        for stage in range(num_tasks):
            entries = records.get(str(stage))
            if entries is None or len(entries) != stage + 1:
                failures.append(f"{name}: stage {stage} has {None if entries is None else len(entries)} entries, expected {stage + 1}")
                continue
            for entry in entries:
                i = entry["eval_task"]
                if not entry.get("complete"):
                    failures.append(f"{name}: stage {stage} eval task {i} incomplete")
                    continue
                cells = entry["cells"]
                total = sum(c[1] for c in cells.values())
                correct = sum(c[0] for c in cells.values())
                if total != eval_counts[i]:
                    failures.append(f"{name}: stage {stage} eval {i} total {total} != audit {eval_counts[i]}")
                role_totals = {}
                for key, (_, n) in cells.items():
                    role = key.split("|")[2]
                    role_totals[role] = role_totals.get(role, 0) + n
                if role_totals != eval_roles[i]:
                    failures.append(f"{name}: stage {stage} eval {i} role totals {role_totals} != audit {eval_roles[i]}")
                derived = 100.0 * correct / total if total else float("nan")
                # accuracy_matrix is accumulated from float32 per-batch values, so
                # it carries ~1e-5 relative error; 1e-3 points is far below anything
                # meaningful while still catching any real bookkeeping mismatch.
                if abs(derived - matrix[i][stage]) > 1e-3:
                    failures.append(f"{name}: stage {stage} eval {i} derived acc {derived:.6f} != matrix {matrix[i][stage]:.6f}")
            stage_summary = summary.get(str(stage))
            if not stage_summary or not stage_summary.get("complete"):
                failures.append(f"{name}: summary for stage {stage} incomplete")
                continue
            group_total = sum(g["total"] for g in stage_summary["by_group"].values())
            domain_total = sum(g["total"] for g in stage_summary["by_domain"].values())
            expected_total = sum(eval_counts[i] for i in range(stage + 1))
            if group_total != expected_total or domain_total != expected_total:
                failures.append(f"{name}: stage {stage} summary totals {group_total}/{domain_total} != {expected_total}")
        preds_path = path / "crossed_predictions.json"
        if not preds_path.is_file():
            failures.append(f"{name}: crossed_predictions.json missing")
        else:
            preds = _load(preds_path)["predictions"]
            for stage in range(num_tasks):
                for i in range(stage + 1):
                    p = preds.get(str(stage), {}).get(str(i))
                    if p is None or len(p) != eval_counts[i]:
                        failures.append(f"{name}: predictions[{stage}][{i}] length {None if p is None else len(p)} != {eval_counts[i]}")
        print(f"[internal] {name}: {num_tasks} stages checked")
    return failures


def compare(new_dir, ref_dir):
    failures = []
    new_cfgs = _configs(new_dir)
    ref_cfgs = _configs(ref_dir)
    common = sorted(set(new_cfgs) & set(ref_cfgs))
    if not common:
        return [f"no common configs between {new_dir} and {ref_dir}"]
    for name in common:
        new = _load(new_cfgs[name] / "crossed_results.json")
        ref = _load(ref_cfgs[name] / "crossed_results.json")
        a = np.array(new["accuracy_matrix"])
        b = np.array(ref["accuracy_matrix"])
        if a.shape != b.shape:
            failures.append(f"{name}: matrix shape {a.shape} != reference {b.shape}")
            continue
        if not np.array_equal(a, b):
            diff = np.argwhere(a != b)
            first_stage = int(diff[:, 1].min())
            max_abs = float(np.abs(a - b).max())
            failures.append(f"{name}: accuracy_matrix differs at {len(diff)} cells; first divergent stage T={first_stage}; "
                            f"max |diff| {max_abs:.3f} pt; first cell {diff[0].tolist()} "
                            f"(new {a[tuple(diff[0])]:.6f} vs ref {b[tuple(diff[0])]:.6f})")
        for key in ("final_head_node_count", "cast_branch_batches", "cast_branch_tasks", "labels_in_head"):
            if new.get(key) != ref.get(key):
                failures.append(f"{name}: {key} differs: {new.get(key)} vs {ref.get(key)}")
        print(f"[compare] {name}: matrix {'identical' if np.array_equal(a, b) else 'DIFFERENT'}, "
              f"final avg new={new['final_average_accuracy']:.6f} ref={ref['final_average_accuracy']:.6f}")
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check-internal", metavar="RUN_DIR", action="append", default=[])
    parser.add_argument("--compare", nargs=2, metavar=("NEW_RUN_DIR", "REF_RUN_DIR"), action="append", default=[])
    args = parser.parse_args()
    if not args.check_internal and not args.compare:
        parser.error("nothing to do")

    failures = []
    for run_dir in args.check_internal:
        failures += check_internal(run_dir)
    for new_dir, ref_dir in args.compare:
        failures += compare(new_dir, ref_dir)

    if failures:
        print("\nFAILED:")
        for line in failures:
            print("  -", line)
        sys.exit(1)
    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
