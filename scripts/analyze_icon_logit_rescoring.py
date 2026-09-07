#!/usr/bin/env python
"""Head-side re-scoring of saved eval logits (docs/icon-style-negatives-plan-zh.md §7.8).

For every run under <root>/seed_*/<config>/ that has crossed_logits.npz, re-scores
the logits of every (stage, eval_task) with the head statistics recorded for that
stage (head_row_norms_by_task[stage]) and reports, per variant:

  orig       argmax over all 100 rows          (must reproduce crossed_predictions.json exactly)
  orig_seen  argmax over the classes seen so far (sanity: untrained rows almost never win)
  cos        argmax over seen of (z - b) / ||w||   = ||f|| cos(f, w): cosine read-out
  normonly   argmax over seen of  z / ||w||         (bias kept)
  nobias     argmax over seen of  z - b             (norm kept)

Metrics: final-stage accuracy matrix + average, the stage-9 group accuracies used
by the plan doc (new_current / return_current / return_past / return_classes_real /
peripheral_old), and the per-task over-firing ratio (share of predictions that land
on a task's heads / share of labels of that task) at the final stage.

    python scripts/analyze_icon_logit_rescoring.py results/runs/<exp> [--json out.json]
    python scripts/analyze_icon_logit_rescoring.py --self-test
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.external.icon.crossed_domainnet import _event_records, _read_manifest  # noqa: E402

VARIANTS = ("orig", "orig_seen", "cos", "normonly", "nobias")


def rescore(z, w_norm, bias, seen, variant):
    """z: (N, C) logits; w_norm, bias: (C,); seen: bool (C,). Returns argmax (N,)."""
    if variant == "orig":
        return z.argmax(axis=1)
    if variant == "orig_seen":
        s = z
    elif variant == "cos":
        s = (z - bias[None, :]) / w_norm[None, :]
    elif variant == "normonly":
        s = z / w_norm[None, :]
    elif variant == "nobias":
        s = z - bias[None, :]
    else:
        raise ValueError(variant)
    s = np.where(seen[None, :], s, -np.inf)
    return s.argmax(axis=1)


def self_test():
    rng = np.random.default_rng(0)
    n, d, c = 64, 16, 10
    f = rng.normal(size=(n, d)); w = rng.normal(size=(c, d)) * rng.uniform(0.2, 5.0, size=(c, 1)); b = rng.normal(size=c)
    z = f @ w.T + b
    w_norm = np.linalg.norm(w, axis=1)
    seen = np.ones(c, dtype=bool)
    cos_direct = (f @ w.T) / (np.linalg.norm(f, axis=1)[:, None] * w_norm[None, :])
    assert np.array_equal(rescore(z, w_norm, b, seen, "cos"), cos_direct.argmax(axis=1)), "cos variant must equal direct cosine argmax"
    assert np.array_equal(rescore(z, w_norm, b, seen, "orig"), z.argmax(axis=1))
    assert np.array_equal(rescore(z, w_norm, b, seen, "nobias"), (f @ w.T).argmax(axis=1))
    assert np.array_equal(rescore(z, w_norm, b, seen, "normonly"), (z / w_norm[None, :]).argmax(axis=1))
    seen2 = seen.copy(); seen2[5:] = False
    assert rescore(z, w_norm, b, seen2, "orig_seen").max() < 5, "unseen rows must never be predicted"
    # scaling one head row (norm inflation) changes orig but not cos
    w2 = w.copy(); w2[3] *= 4.0; z2 = f @ w2.T + b
    assert not np.array_equal(z2.argmax(axis=1), z.argmax(axis=1))
    assert np.array_equal(rescore(z2, np.linalg.norm(w2, axis=1), b, seen, "cos"), rescore(z, w_norm, b, seen, "cos"))
    print("unit e) logit re-scoring OK (cos == direct cosine argmax; row scaling invisible to cos)")


def analyse_run(run_dir, task_config, recs, num_tasks):
    r = json.load(open(run_dir / "crossed_results.json"))
    pred = json.load(open(run_dir / "crossed_predictions.json"))["predictions"]
    logits = np.load(run_dir / "crossed_logits.npz")
    norms = r["head_row_norms_by_task"]
    num_classes = len(r["labels_in_head"])
    out = {"final_stage": num_tasks - 1, "variants": {}}
    seen_upto = {}
    seen_mask = np.zeros(num_classes, dtype=bool)
    for t in range(num_tasks):
        seen_mask[task_config[str(t)]["new_classes"]] = True
        seen_upto[t] = seen_mask.copy()
    n_orig_unseen = 0
    for v in VARIANTS:
        acc = np.zeros((num_tasks, num_tasks))
        stage_groups = {}
        for S in range(num_tasks):
            w_norm = np.asarray(norms[str(S)]["weight_norm"], dtype=np.float64)
            bias = np.asarray(norms[str(S)]["bias"], dtype=np.float64)
            ret_classes = set(task_config[str(S)].get("style_classes") or [])
            groups = defaultdict(lambda: [0, 0]); task_pred = np.zeros(num_tasks); task_label = np.zeros(num_tasks)
            cls_task = {c: t for t in range(num_tasks) for c in task_config[str(t)]["new_classes"]}
            for i in range(S + 1):
                z = logits[f"s{S}_t{i}"].astype(np.float64)
                y = rescore(z, w_norm, bias, seen_upto[S], v)
                labels = np.array([int(rec["class_id"]) for rec in recs[i]])
                assert len(labels) == len(y), (run_dir, S, i, len(labels), len(y))
                if v == "orig":
                    saved = np.array(pred[str(S)][str(i)])
                    assert np.array_equal(y, saved), f"{run_dir}: orig re-scoring does not reproduce saved predictions at S={S} i={i}"
                    n_orig_unseen += int((~seen_upto[S][y]).sum())
                acc[i, S] = 100.0 * (y == labels).mean()
                for rec, yy, ll in zip(recs[i], y, labels):
                    if i == S and rec["role"] == "task_new":
                        g = "new_current"
                    elif i == S and rec["role"] == "return_current":
                        g = "return_current"
                    elif rec["role"] == "return_current":
                        g = "return_past"
                    elif ll in ret_classes:
                        g = "return_classes_real"
                    else:
                        g = "peripheral_old"
                    groups[g][1] += 1; groups[g][0] += int(yy == ll)
                    task_label[cls_task[int(ll)]] += 1
                    if int(yy) in cls_task:
                        task_pred[cls_task[int(yy)]] += 1
            tot = task_label.sum()
            overfire = [float(task_pred[t] / tot / (task_label[t] / tot)) if task_label[t] else None for t in range(num_tasks)]
            stage_groups[S] = {"groups": {g: 100.0 * c / n for g, (c, n) in groups.items()}, "overfire": overfire}
        out["variants"][v] = {
            "accuracy_matrix": acc.tolist(),
            "final_task_accuracies": acc[:, num_tasks - 1].tolist(),
            "final_average_accuracy": float(acc[:, num_tasks - 1].mean()),
            "final_groups": stage_groups[num_tasks - 1]["groups"],
            "final_overfire": stage_groups[num_tasks - 1]["overfire"],
            "stage_groups": {str(k): val for k, val in stage_groups.items()},
        }
    out["orig_predictions_on_unseen_rows"] = n_orig_unseen
    out["json_final_average_accuracy"] = r["final_average_accuracy"]
    assert abs(out["variants"]["orig"]["final_average_accuracy"] - r["final_average_accuracy"]) < 1e-6, \
        f"{run_dir}: recomputed final average differs from crossed_results.json"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?")
    ap.add_argument("--json")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        self_test(); return
    root = Path(a.root)
    runs = sorted(root.glob("seed_*/*/crossed_logits.npz"))
    if not runs:
        sys.exit(f"no crossed_logits.npz under {root}")
    cfg0 = json.load(open(runs[0].parent / "config.json"))
    meta = Path(cfg0["crossed_metadata_path"]); split = cfg0["crossed_eval_split"]
    task_config = json.load(open(meta / "task_config.json"))
    eval_records = _read_manifest(meta / f"{split}.txt")
    num_tasks = int(cfg0["num_tasks"])
    eval_limit = int(cfg0.get("crossed_max_eval_per_class_domain", 0) or 0)
    recs = {t: _event_records(eval_records, t, task_config[str(t)], eval_limit) for t in range(num_tasks)}
    results = {}
    print(f"root: {root}   split: {split}   tasks: {num_tasks}   runs: {len(runs)}")
    for path in runs:
        run_dir = path.parent; key = f"{run_dir.parent.name}/{run_dir.name}"
        res = analyse_run(run_dir, task_config, recs, num_tasks); results[key] = res
        print(f"\n=== {key}  (orig final avg {res['json_final_average_accuracy']:.3f}; orig predictions on unseen rows: {res['orig_predictions_on_unseen_rows']}) ===")
        gs = ["new_current", "return_current", "return_past", "return_classes_real", "peripheral_old"]
        print(f"{'variant':10s} {'final':>7s} " + " ".join(f"{g[:11]:>11s}" for g in gs) + "  | overfire S=final per task")
        for v in VARIANTS:
            vv = res["variants"][v]
            print(f"{v:10s} {vv['final_average_accuracy']:7.3f} " + " ".join(f"{vv['final_groups'].get(g, float('nan')):11.2f}" for g in gs)
                  + "  | " + " ".join(f"{x:.2f}" if x is not None else "  - " for x in vv["final_overfire"]))
    # closure vs the adapter_only baseline of the same seed
    by_seed = defaultdict(dict)
    for key, res in results.items():
        seed, cfg = key.split("/"); by_seed[seed][cfg] = res
    for seed, cfgs in sorted(by_seed.items()):
        base = cfgs.get("adapter_only")
        if base is None:
            continue
        b0 = base["variants"]["orig"]["final_average_accuracy"]
        print(f"\n--- {seed}: gap closure vs adapter_only orig ({b0:.3f}); baseline under each variant: "
              + ", ".join(f"{v} {base['variants'][v]['final_average_accuracy']:+.2f}" for v in VARIANTS[1:]) + " (delta vs orig) ---")
        for cfg, res in sorted(cfgs.items()):
            if cfg == "adapter_only":
                continue
            o = res["variants"]["orig"]["final_average_accuracy"]; gap = b0 - o
            line = f"{cfg:36s} orig {o:.3f} gap {gap:+.3f} | "
            for v in VARIANTS[2:]:
                d = res["variants"][v]["final_average_accuracy"] - o
                line += f"{v} {d:+.2f} ({d / gap:+.0%} of gap)  " if abs(gap) > 1e-9 else f"{v} {d:+.2f}  "
            print(line)
    if a.json:
        slim = {k: {"orig_predictions_on_unseen_rows": v["orig_predictions_on_unseen_rows"],
                    "variants": {vn: {kk: vv for kk, vv in vd.items() if kk != "stage_groups"} | {"stage_groups": vd["stage_groups"]}
                                 for vn, vd in v["variants"].items()}} for k, v in results.items()}
        with open(a.json, "w") as h:
            json.dump(slim, h, indent=1)


if __name__ == "__main__":
    main()
