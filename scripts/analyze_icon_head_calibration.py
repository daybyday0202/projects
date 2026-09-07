#!/usr/bin/env python
"""Inference-time head calibration of the adapter_only baseline, evaluated on saved eval logits
(docs/icon-style-negatives-plan-zh.md §8). Zero training: every variant is a re-scoring of the
logits saved by the (gated, read-only) export, using the head statistics of the same stage.

Variants (argmax over the classes seen so far; per-stage w_norm / bias from head_row_norms_by_task[S]):
  orig            argmax over all rows (must reproduce crossed_predictions.json exactly)
  nobias          z - b                                 (§7.9 R3: bias is the larger head-side term)
  bias_taskmean   z - mean_{c' in task(c)} b_c'         (remove only the between-task bias offset)
  wa              (z - b) * g_task(c) + b,  g_t = mean||w||_task0 / mean||w||_task t   (weight aligning, bias kept)
  wa_nobias       (z - b) * g_task(c)                  (weight aligning, bias dropped)
  cos             (z - b) / ||w||                       (reference; §7.8)

Per run: final average accuracy, S=final group accuracies (new_current / return_current / return_past /
return_classes_real / peripheral_old), per-task over-firing ratio, and the style-magnet share
(S=final return_current errors predicted into the magnet classes). Across seeds: mean +- sd of the
deltas vs orig and the pre-registered §8 screen (SCREEN PASS / FAIL per variant).

    python scripts/analyze_icon_head_calibration.py results/runs/<exp> [--json out.json]
    python scripts/analyze_icon_head_calibration.py --self-test
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.external.icon.crossed_domainnet import _event_records, _read_manifest  # noqa: E402

VARIANTS = ("orig", "nobias", "bias_taskmean", "wa", "wa_nobias", "cos")
GROUPS = ("new_current", "return_current", "return_past", "return_classes_real", "peripheral_old")
# §8 pre-registered val screen (mean over seeds): final not worse than -0.20, return_current +2.0 or better,
# return_past not worse than -1.0, and return_current improves in every seed.
SCREEN = {"final": -0.20, "return_current": 2.0, "return_past": -1.0}


def calibrate(z, w_norm, bias, cls_task, seen, variant):
    """z (N,C) logits; w_norm, bias (C,); cls_task (C,) int task id per class; seen bool (C,). Returns argmax (N,)."""
    if variant == "orig":
        return z.argmax(axis=1)
    if variant == "nobias":
        s = z - bias[None, :]
    elif variant == "bias_taskmean":
        tm = np.zeros_like(bias)
        for t in np.unique(cls_task[seen]):
            m = seen & (cls_task == t)
            tm[m] = bias[m].mean()
        s = z - tm[None, :]
    elif variant in ("wa", "wa_nobias"):
        g = np.ones_like(w_norm)
        ref = w_norm[seen & (cls_task == cls_task[seen].min())].mean()
        for t in np.unique(cls_task[seen]):
            m = seen & (cls_task == t)
            g[m] = ref / w_norm[m].mean()
        s = (z - bias[None, :]) * g[None, :]
        if variant == "wa":
            s = s + bias[None, :]
    elif variant == "cos":
        s = (z - bias[None, :]) / w_norm[None, :]
    else:
        raise ValueError(variant)
    s = np.where(seen[None, :], s, -np.inf)
    return s.argmax(axis=1)


def self_test():
    rng = np.random.default_rng(0)
    n, d, c = 256, 16, 10
    cls_task = np.repeat(np.arange(5), 2)
    f = rng.normal(size=(n, d)); w = rng.normal(size=(c, d)); b = rng.normal(size=c) * 0.5
    z = f @ w.T + b; w_norm = np.linalg.norm(w, axis=1); seen = np.ones(c, dtype=bool)
    assert np.array_equal(calibrate(z, w_norm, b, cls_task, seen, "orig"), z.argmax(1))
    assert np.array_equal(calibrate(z, w_norm, b, cls_task, seen, "nobias"), (f @ w.T).argmax(1))
    cosd = (f @ w.T) / (np.linalg.norm(f, axis=1)[:, None] * w_norm[None, :])
    assert np.array_equal(calibrate(z, w_norm, b, cls_task, seen, "cos"), cosd.argmax(1))
    # shifting all biases of one task by a constant changes orig but is invisible to bias_taskmean
    b2 = b.copy(); b2[cls_task == 4] += 3.0; z2 = f @ w.T + b2
    assert not np.array_equal(z2.argmax(1), z.argmax(1))
    assert np.array_equal(calibrate(z2, w_norm, b2, cls_task, seen, "bias_taskmean"), calibrate(z, w_norm, b, cls_task, seen, "bias_taskmean"))
    # bias_taskmean keeps within-task bias differences: differs from nobias when within-task bias varies
    assert not np.array_equal(calibrate(z, w_norm, b, cls_task, seen, "bias_taskmean"), calibrate(z, w_norm, b, cls_task, seen, "nobias"))
    # scaling all rows of one task changes orig but is invisible to wa / wa_nobias (per-task mean-norm alignment)
    w3 = w.copy(); w3[cls_task == 4] *= 4.0; z3 = f @ w3.T + b; n3 = np.linalg.norm(w3, axis=1)
    assert not np.array_equal(z3.argmax(1), z.argmax(1))
    for v in ("wa", "wa_nobias"):
        assert np.array_equal(calibrate(z3, n3, b, cls_task, seen, v), calibrate(z, w_norm, b, cls_task, seen, v)), v
    # with equal per-task mean norms wa == orig-on-seen and wa_nobias == nobias
    w4 = w / w_norm[:, None]; z4 = f @ w4.T + b; n4 = np.ones(c)
    assert np.array_equal(calibrate(z4, n4, b, cls_task, seen, "wa"), z4.argmax(1))
    assert np.array_equal(calibrate(z4, n4, b, cls_task, seen, "wa_nobias"), calibrate(z4, n4, b, cls_task, seen, "nobias"))
    # unseen rows never win
    seen2 = seen.copy(); seen2[6:] = False
    for v in VARIANTS[1:]:
        assert calibrate(z, w_norm, b, cls_task, seen2, v).max() < 6, v
    print("self-test OK: bias_taskmean invariant to per-task bias shift; wa invariant to per-task row scaling; cos == direct cosine")


def analyse_run(run_dir, task_config, recs, num_tasks, magnet_classes):
    r = json.load(open(run_dir / "crossed_results.json"))
    pred = json.load(open(run_dir / "crossed_predictions.json"))["predictions"]
    logits = np.load(run_dir / "crossed_logits.npz")
    norms = r["head_row_norms_by_task"]
    num_classes = len(r["labels_in_head"])
    cls_task_d = {c: t for t in range(num_tasks) for c in task_config[str(t)]["new_classes"]}
    cls_task = np.array([cls_task_d[c] for c in range(num_classes)])
    seen_upto = {}; seen_mask = np.zeros(num_classes, dtype=bool)
    for t in range(num_tasks):
        seen_mask[task_config[str(t)]["new_classes"]] = True; seen_upto[t] = seen_mask.copy()
    S = num_tasks - 1
    labels = {i: np.array([int(rec["class_id"]) for rec in recs[i]]) for i in range(num_tasks)}
    out = {"variants": {}}
    for v in VARIANTS:
        acc = np.zeros((num_tasks, num_tasks))
        for st in range(num_tasks):
            w_norm = np.asarray(norms[str(st)]["weight_norm"], dtype=np.float64)
            bias = np.asarray(norms[str(st)]["bias"], dtype=np.float64)
            for i in range(st + 1):
                y = calibrate(logits[f"s{st}_t{i}"].astype(np.float64), w_norm, bias, cls_task, seen_upto[st], v)
                assert len(y) == len(labels[i]), (run_dir, st, i)
                if v == "orig":
                    assert np.array_equal(y, np.array(pred[str(st)][str(i)])), f"{run_dir}: orig does not reproduce saved predictions S={st} i={i}"
                acc[i, st] = 100.0 * (y == labels[i]).mean()
        # final-stage groups, over-firing, magnet share
        w_norm = np.asarray(norms[str(S)]["weight_norm"], dtype=np.float64); bias = np.asarray(norms[str(S)]["bias"], dtype=np.float64)
        ret_classes = set(task_config[str(S)].get("style_classes") or [])
        groups = defaultdict(lambda: [0, 0]); tp = np.zeros(num_tasks); tl = np.zeros(num_tasks); mag = [0, 0]
        for i in range(S + 1):
            y = calibrate(logits[f"s{S}_t{i}"].astype(np.float64), w_norm, bias, cls_task, seen_upto[S], v)
            for rec, yy, ll in zip(recs[i], y, labels[i]):
                if i == S and rec["role"] == "task_new": g = "new_current"
                elif i == S and rec["role"] == "return_current": g = "return_current"
                elif rec["role"] == "return_current": g = "return_past"
                elif ll in ret_classes: g = "return_classes_real"
                else: g = "peripheral_old"
                groups[g][1] += 1; groups[g][0] += int(yy == ll)
                tl[cls_task[ll]] += 1; tp[cls_task[int(yy)]] += 1
                if g == "return_current" and yy != ll:
                    mag[1] += 1; mag[0] += int(int(yy) in magnet_classes)
        tot = tl.sum()
        out["variants"][v] = {
            "final_average_accuracy": float(acc[:, S].mean()),
            "final_task_accuracies": acc[:, S].tolist(),
            "accuracy_matrix": acc.tolist(),
            "final_groups": {g: 100.0 * c / n for g, (c, n) in groups.items()},
            "final_overfire": [float(tp[t] / tot / (tl[t] / tot)) if tl[t] else None for t in range(num_tasks)],
            "magnet_share": {"errors": mag[1], "into_magnet": mag[0], "share": (mag[0] / mag[1]) if mag[1] else None},
        }
    out["json_final_average_accuracy"] = r["final_average_accuracy"]
    assert abs(out["variants"]["orig"]["final_average_accuracy"] - r["final_average_accuracy"]) < 1e-6, run_dir
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?"); ap.add_argument("--json"); ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--config", default="adapter_only")
    a = ap.parse_args()
    if a.self_test:
        self_test(); return
    root = Path(a.root)
    runs = sorted(root.glob(f"seed_*/{a.config}/crossed_logits.npz"))
    if not runs:
        sys.exit(f"no crossed_logits.npz under {root}/seed_*/{a.config}")
    cfg0 = json.load(open(runs[0].parent / "config.json"))
    meta = Path(cfg0["crossed_metadata_path"]); split = cfg0["crossed_eval_split"]
    task_config = json.load(open(meta / "task_config.json"))
    eval_records = _read_manifest(meta / f"{split}.txt")
    num_tasks = int(cfg0["num_tasks"]); S = num_tasks - 1
    eval_limit = int(cfg0.get("crossed_max_eval_per_class_domain", 0) or 0)
    recs = {t: _event_records(eval_records, t, task_config[str(t)], eval_limit) for t in range(num_tasks)}
    magnet_classes = set(task_config.get("3", {}).get("style_classes") or range(5))
    print(f"root: {root}   split: {split}   tasks: {num_tasks}   config: {a.config}   seeds: {len(runs)}   magnet classes (task-3 return set): {sorted(magnet_classes)}")
    results = {}
    for path in runs:
        run_dir = path.parent; seed = run_dir.parent.name
        res = analyse_run(run_dir, task_config, recs, num_tasks, magnet_classes); results[seed] = res
        print(f"\n=== {seed}  (orig final avg {res['json_final_average_accuracy']:.3f}) ===")
        print(f"{'variant':14s} {'final':>7s} " + " ".join(f"{g[:11]:>11s}" for g in GROUPS) + f" {'magnet%':>8s} | overfire S={S} per task")
        for v in VARIANTS:
            vv = res["variants"][v]; ms = vv["magnet_share"]
            print(f"{v:14s} {vv['final_average_accuracy']:7.3f} " + " ".join(f"{vv['final_groups'].get(g, float('nan')):11.2f}" for g in GROUPS)
                  + f" {100 * ms['share'] if ms['share'] is not None else float('nan'):5.1f}/{ms['errors']:<3d}"
                  + " | " + " ".join(f"{x:.2f}" if x is not None else "  - " for x in vv["final_overfire"]))
    # cross-seed deltas vs orig and the pre-registered screen
    seeds = sorted(results)
    print(f"\n--- deltas vs orig, mean +- sd over {len(seeds)} seeds; screen: final >= {SCREEN['final']:+.2f}, return_current >= {SCREEN['return_current']:+.1f} (every seed > 0), return_past >= {SCREEN['return_past']:+.1f} ---")
    summary = {}
    for v in VARIANTS[1:]:
        d = {}
        for key in ("final",) + GROUPS:
            vals = []
            for s in seeds:
                o = results[s]["variants"]["orig"]; c = results[s]["variants"][v]
                vals.append((c["final_average_accuracy"] - o["final_average_accuracy"]) if key == "final"
                            else (c["final_groups"].get(key, np.nan) - o["final_groups"].get(key, np.nan)))
            d[key] = (float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, vals)
        ok = (d["final"][0] >= SCREEN["final"] and d["return_current"][0] >= SCREEN["return_current"]
              and d["return_past"][0] >= SCREEN["return_past"] and all(x > 0 for x in d["return_current"][2]))
        summary[v] = {k: {"mean": m, "sd": sd, "per_seed": vals} for k, (m, sd, vals) in d.items()} | {"screen_pass": bool(ok)}
        print(f"{v:14s} " + "  ".join(f"{k[:11]} {m:+.2f}+-{sd:.2f}" for k, (m, sd, _) in d.items()) + f"  -> SCREEN {'PASS' if ok else 'FAIL'}")
    if a.json:
        with open(a.json, "w") as h:
            json.dump({"per_seed": results, "summary": summary, "screen": SCREEN}, h, indent=1)


if __name__ == "__main__":
    main()
