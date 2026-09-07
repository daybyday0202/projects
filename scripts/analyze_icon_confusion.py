#!/usr/bin/env python
"""Where do the drift-domain (return_current) errors go?

Reads crossed_predictions.json of every run under a multi-seed root and, for each
drift task T evaluated right after training T, splits the misclassified
return_current samples by what the predicted class is:

  new_this_task        a new class of task T (task-boundary confusion)
  return_same_task     another returning class of task T (same domain trained)
  old_same_style       an older class trained earlier in the SAME style domain
  old_other_style      an older class trained earlier in a different style domain
  old_real_only        an older class seen only in `real`

The chance level for `old_style_trained` is the share of such classes among all
older classes, so the ratio tells whether errors are drawn towards style-trained
classes.  Also lists the most frequent (true -> predicted) pairs with class names,
and the same breakdown for the returning classes' `real` images, to separate
"the class is hard" from "the style is confusing".

    python scripts/analyze_icon_confusion.py results/runs/icon-8task-multiseed-<stamp>
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.external.icon.crossed_domainnet import _event_records, _read_manifest  # noqa: E402


def main(root):
    root = Path(root)
    runs = sorted(root.glob("seed_*/*/crossed_predictions.json"))
    if not runs:
        sys.exit(f"no crossed_predictions.json under {root}")
    cfg0 = json.load(open(runs[0].parent / "config.json"))
    meta = Path(cfg0["crossed_metadata_path"])
    split = cfg0["crossed_eval_split"]
    task_config = json.load(open(meta / "task_config.json"))
    names = {v: k for k, v in json.load(open(meta / "class_mapping.json")).items()}
    eval_records = _read_manifest(meta / f"{split}.txt")
    num_tasks = int(cfg0["num_tasks"])
    # honour the eval subsampling used by the run (0 = full split), e.g. gate smokes
    eval_limit = int(cfg0.get("crossed_max_eval_per_class_domain", 0) or 0)
    recs = {t: _event_records(eval_records, t, task_config[str(t)], eval_limit) for t in range(num_tasks)}
    style_trained_upto = {}  # class -> set(style domains) trained in tasks < t
    seen = defaultdict(set)
    for t in range(num_tasks):
        style_trained_upto[t] = {k: set(v) for k, v in seen.items()}
        for k in task_config[str(t)].get("style_classes") or []:
            seen[k].add(task_config[str(t)]["style_domain"])
    drift_tasks = [t for t in range(num_tasks) if task_config[str(t)].get("style_classes")]

    per_cfg = defaultdict(lambda: defaultdict(Counter))       # cfg -> T -> category counts
    per_cfg_real = defaultdict(lambda: defaultdict(Counter))  # same for return classes' real images
    pairs = defaultdict(Counter)                               # T -> (true,pred) counts (all runs)
    for path in runs:
        cfg = path.parent.name
        pred = json.load(open(path))["predictions"]
        for T in drift_tasks:
            c = task_config[str(T)]
            new_c = set(c["new_classes"]); ret_c = set(c["style_classes"])
            old_c = {k for t in range(T) for k in task_config[str(t)]["new_classes"]} - ret_c
            dom_T = c["style_domain"]
            same = {k for k, d in style_trained_upto[T].items() if dom_T in d} - ret_c
            other = {k for k in style_trained_upto[T]} - same - ret_c
            per_cfg[cfg][T]["chance_old_same_style"] += len(same)
            per_cfg[cfg][T]["chance_old_other_style"] += len(other)
            per_cfg[cfg][T]["n_old_classes"] += len(old_c)
            per_cfg_real[cfg][T]["chance_old_same_style"] += len(same)
            per_cfg_real[cfg][T]["chance_old_other_style"] += len(other)
            per_cfg_real[cfg][T]["n_old_classes"] += len(old_c)
            p = pred[str(T)][str(T)]
            assert len(p) == len(recs[T]), (path, T, len(p), len(recs[T]))
            for r, y in zip(recs[T], p):
                if r["role"] != "return_current":
                    continue
                per_cfg[cfg][T]["total"] += 1
                if y == r["class_id"]:
                    per_cfg[cfg][T]["correct"] += 1; continue
                pairs[T][(r["class_id"], y)] += 1
                if y in new_c: k = "new_this_task"
                elif y in ret_c: k = "return_same_task"
                elif y in same: k = "old_same_style"
                elif y in other: k = "old_other_style"
                else: k = "old_real_only"
                per_cfg[cfg][T][k] += 1
            # real images of the returning classes live in their original task's eval set
            for t0 in range(T):
                p0 = pred[str(T)][str(t0)]
                for r, y in zip(recs[t0], p0):
                    if r["role"] != "task_new" or r["class_id"] not in ret_c:
                        continue
                    per_cfg_real[cfg][T]["total"] += 1
                    if y == r["class_id"]:
                        per_cfg_real[cfg][T]["correct"] += 1; continue
                    if y in new_c: k = "new_this_task"
                    elif y in ret_c: k = "return_same_task"
                    elif y in same: k = "old_same_style"
                    elif y in other: k = "old_other_style"
                    else: k = "old_real_only"
                    per_cfg_real[cfg][T][k] += 1

    cats = ["new_this_task", "return_same_task", "old_same_style", "old_other_style", "old_real_only"]
    n_runs_per_cfg = len(runs) // len(per_cfg)
    print(f"root: {root}   split: {split}   runs: {len(runs)} ({n_runs_per_cfg} seeds x {len(per_cfg)} configs)")
    for title, table in (("return_current (drift-domain images) errors, summed over seeds", per_cfg),
                         ("same returning classes, their REAL images, errors summed over seeds", per_cfg_real)):
        print(f"\n== {title} ==")
        print(f"{'config':16s} {'T':>2s} {'dom':8s} {'acc%':>6s} {'errors':>6s}  " + "  ".join(f"{c:>17s}" for c in cats) + "   chance(same/other style)")
        for cfg in sorted(table):
            for T in drift_tasks:
                d = table[cfg][T]; err = d["total"] - d["correct"]
                dom = task_config[str(T)]["style_domain"]
                n_old = max(d["n_old_classes"], 1)
                cells = "  ".join(f"{d[c]:5d} ({100*d[c]/max(err,1):4.0f}%)".rjust(17) for c in cats)
                print(f"{cfg:16s} {T:2d} {dom:8s} {100*d['correct']/d['total']:6.1f} {err:6d}  {cells}   "
                      f"{100*d['chance_old_same_style']/n_old:3.0f}% / {100*d['chance_old_other_style']/n_old:3.0f}%")
    print("\n== most frequent return_current confusions (true -> predicted), all runs pooled ==")
    for T in drift_tasks:
        dom = task_config[str(T)]["style_domain"]; tot = sum(pairs[T].values())
        print(f"-- T={T} ({dom}), {tot} errors over {len(runs)} runs")
        for (a, b), n in pairs[T].most_common(8):
            tag = ("NEW" if b in task_config[str(T)]["new_classes"] else "RET" if b in task_config[str(T)]["style_classes"]
                   else "SAME-STY" if task_config[str(T)]["style_domain"] in style_trained_upto[T].get(b, set())
                   else "OTHER-STY" if b in style_trained_upto[T] else "old")
            print(f"   {names[a]:14s} -> {names[b]:14s} [{tag}] {n:3d} ({100*n/tot:4.1f}%)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/runs")
