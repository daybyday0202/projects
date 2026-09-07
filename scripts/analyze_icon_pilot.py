#!/usr/bin/env python
"""Summarise ICON crossed-stream pilot runs by evaluation group.

Usage
-----
    python scripts/analyze_icon_pilot.py results/runs/<run> [results/runs/<run2> ...]

Each run directory either contains one sub-directory per config
(``<run>/adapter_only/crossed_results.json``) or one sub-directory per seed,
each holding the configs (``<run>/seed_1/adapter_only/...``). When several
seeds are found the tables report ``mean ± std`` over seeds.

The script only reads ``crossed_results.json`` / ``crossed_predictions.json``
and ``crossed_data_audit.json``; it never touches training code.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

CONFIG_ORDER = ["adapter_only", "adapter_cast", "adapter_ic", "adapter_cast_ic"]
GROUP_ORDER = [
    "new_current",
    "return_current",
    "return_past",
    "return_classes_real",
    "peripheral_old",
]


def _load(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def discover_runs(run_dirs):
    """Return {config: [run_dict, ...]} across all seeds/run dirs."""
    found = defaultdict(list)
    for run_dir in run_dirs:
        run_dir = Path(run_dir)
        candidates = []
        for sub in sorted(run_dir.iterdir()):
            if not sub.is_dir():
                continue
            if (sub / "crossed_results.json").is_file():
                candidates.append((sub.name, sub))
            else:
                for cfg_dir in sorted(sub.iterdir()):
                    if cfg_dir.is_dir() and (cfg_dir / "crossed_results.json").is_file():
                        candidates.append((cfg_dir.name, cfg_dir))
        for name, path in candidates:
            found[name].append({
                "path": path,
                "results": _load(path / "crossed_results.json"),
                "audit": (
                    _load(path / "crossed_data_audit.json")
                    if (path / "crossed_data_audit.json").is_file() else None
                ),
            })
    return found


def _fmt(values):
    values = [v for v in values if v is not None]
    if not values:
        return "   n/a  "
    if len(values) == 1:
        return f"{values[0]:7.2f} "
    return f"{np.mean(values):6.2f}±{np.std(values, ddof=0):4.2f}"


def _stage_group(results, stage, group, kind="by_group"):
    summary = results.get("group_summary", {}).get(str(stage))
    if not summary or not summary.get("complete"):
        return None
    cell = summary[kind].get(group)
    return None if cell is None else cell["accuracy"]


def print_overview(found):
    configs = [c for c in CONFIG_ORDER if c in found] + sorted(
        c for c in found if c not in CONFIG_ORDER
    )
    print("\n== Overview (final stage) ==")
    print(f"{'config':18s} {'seeds':>5s} {'avg_acc(task-w)':>16s} {'avg_acc(sample-w)':>18s} "
          f"{'nodes':>6s} {'cast_batches':>12s} {'unfrozen?':>9s}")
    for cfg in configs:
        runs = found[cfg]
        final_stage = str(runs[0]["results"]["accuracy_matrix"].__len__() - 1)
        task_w = [r["results"]["final_average_accuracy"] for r in runs]
        sample_w = [
            (r["results"].get("group_summary", {}).get(final_stage, {})
             .get("overall_sample_weighted", {}) or {}).get("accuracy")
            for r in runs
        ]
        nodes = sorted({r["results"]["final_head_node_count"] for r in runs})
        cast = sorted({r["results"]["cast_branch_batches"] for r in runs})
        unfrozen = []
        for r in runs:
            log = r["path"] / "stdout.log"
            if log.is_file():
                text = log.read_text(errors="ignore")
                unfrozen.append(
                    f"{text.count('Unfreezing adapter')}/{text.count('Freezing adapter')}"
                )
        print(f"{cfg:18s} {len(runs):5d} {_fmt(task_w):>16s} {_fmt(sample_w):>18s} "
              f"{str(nodes):>6s} {str(cast):>12s} {','.join(sorted(set(unfrozen))):>9s}")
    return configs


def print_group_table(found, configs, group, stages):
    print(f"\n== {group} accuracy by stage (after training task T) ==")
    header = f"{'config':18s}" + "".join(f"{'T=' + str(s):>12s}" for s in stages)
    print(header)
    for cfg in configs:
        row = f"{cfg:18s}"
        for stage in stages:
            row += f"{_fmt([_stage_group(r['results'], stage, group) for r in found[cfg]]):>12s}"
        print(row)


def print_domain_table(found, configs, final_stage):
    print(f"\n== accuracy by image domain at final stage T={final_stage} ==")
    domains = set()
    for cfg in configs:
        for r in found[cfg]:
            s = r["results"].get("group_summary", {}).get(str(final_stage), {})
            domains.update((s.get("by_domain") or {}).keys())
    domains = sorted(domains)
    print(f"{'config':18s}" + "".join(f"{d:>12s}" for d in domains))
    for cfg in configs:
        row = f"{cfg:18s}"
        for d in domains:
            row += f"{_fmt([_stage_group(r['results'], final_stage, d, 'by_domain') for r in found[cfg]]):>12s}"
        print(row)


def print_drift_confusion(found, configs, drift_stages, metadata_root):
    """Confusion of drift-domain samples inside their own mixed task."""
    if metadata_root is None:
        return
    metadata_root = Path(metadata_root)
    task_config = _load(metadata_root / "task_config.json")
    print("\n== drift-domain samples in their own mixed task: "
          "correct / predicted-as-new-class-of-this-task / other ==")
    print(f"{'config':18s}" + "".join(f"{'T=' + str(s):>26s}" for s in drift_stages))
    for cfg in configs:
        row = f"{cfg:18s}"
        for stage in drift_stages:
            triples = []
            for run in found[cfg]:
                pred_path = run["path"] / "crossed_predictions.json"
                if not pred_path.is_file():
                    continue
                eval_split = (run["audit"] or {}).get("eval_manifest", "test.txt")
                eval_limit = int((run["audit"] or {}).get("max_eval_per_class_domain", 0))
                records = _eval_records(metadata_root, eval_split, stage, task_config, eval_limit)
                preds = _load(pred_path)["predictions"].get(str(stage), {}).get(str(stage))
                if preds is None or len(preds) != len(records):
                    continue
                new_classes = set(task_config[str(stage)]["new_classes"] or [])
                correct = as_new = other = 0
                for rec, pred in zip(records, preds):
                    if rec["role"] != "return_current":
                        continue
                    if pred == rec["class_id"]:
                        correct += 1
                    elif pred in new_classes:
                        as_new += 1
                    else:
                        other += 1
                total = correct + as_new + other
                if total:
                    triples.append((100 * correct / total, 100 * as_new / total, 100 * other / total))
            if triples:
                arr = np.array(triples)
                m = arr.mean(axis=0)
                row += f"{m[0]:7.1f} /{m[1]:6.1f} /{m[2]:6.1f}    "
            else:
                row += f"{'n/a':>26s}"
        print(row)


def _eval_records(metadata_root, eval_split, stage, task_config, limit=0):
    """Mirror crossed_domainnet._event_records ordering for the eval manifest."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.external.icon.crossed_domainnet import _event_records, _read_manifest  # noqa: E402

    records = _read_manifest(metadata_root / eval_split)
    return _event_records(records, stage, task_config[str(stage)], limit)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dirs", nargs="+", help="results/runs/<run> directories")
    parser.add_argument("--metadata", default="data/domainnet/metadata/controlled",
                        help="metadata directory used by the runs (for drift confusion)")
    parser.add_argument("--json", default=None, help="also dump the collected tables to this JSON path")
    args = parser.parse_args()

    found = discover_runs(args.run_dirs)
    if not found:
        sys.exit("No crossed_results.json found under the given directories")

    configs = print_overview(found)
    any_run = next(iter(found.values()))[0]
    num_tasks = len(any_run["results"]["accuracy_matrix"])
    stages = list(range(num_tasks))
    final_stage = num_tasks - 1

    has_groups = any(
        r["results"].get("group_summary") for runs in found.values() for r in runs
    )
    if not has_groups:
        print("\n(no group_summary in these runs; they predate the group-metric change)")
        return

    drift_stages = []
    for stage in stages:
        if any(_stage_group(r["results"], stage, "return_current") is not None
               for runs in found.values() for r in runs):
            drift_stages.append(stage)

    print_group_table(found, configs, "return_current", drift_stages)
    print_group_table(found, configs, "return_past", [s for s in stages if s > (drift_stages[0] if drift_stages else num_tasks)])
    print_group_table(found, configs, "return_classes_real", drift_stages)
    print_group_table(found, configs, "new_current", stages)
    print_group_table(found, configs, "peripheral_old", stages[1:])
    print_domain_table(found, configs, final_stage)
    metadata = Path(args.metadata)
    print_drift_confusion(found, configs, drift_stages, metadata if metadata.is_dir() else None)

    if args.json:
        dump = {}
        for cfg in configs:
            dump[cfg] = [
                {"path": str(r["path"]), "group_summary": r["results"].get("group_summary"),
                 "final_average_accuracy": r["results"]["final_average_accuracy"]}
                for r in found[cfg]
            ]
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(dump, handle, indent=2)
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
