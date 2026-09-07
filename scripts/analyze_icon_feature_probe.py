#!/usr/bin/env python
"""Feature-side probe of the style magnet on the adapter_only baseline
(docs/icon-style-negatives-plan-zh.md §9). Zero training.

Inputs are the pre-head features exported by the (gated, read-only) engine capture:
crossed_features.npz (primary adapter branch) and crossed_features_ema.npz (EMA adapter
branch), both keyed s<stage>_t<eval task>, plus final_head.pt (shared head) and the usual
crossed_results.json / crossed_predictions.json / crossed_logits.npz.

Protocol: everything that is *fitted* (style directions, class centroids, domain centroids)
is fitted on the --fit run (val split); everything that is *judged* is computed on the --eval
run (test split) of the same seed. Both runs must come from the same trained model
(identical head_row_fingerprints), which holds because training never touches the eval split.
Passing the same root for --fit and --eval gives the in-sample (screening) numbers.

At the final stage S the saved output the engine takes its argmax from is
  max_over_branches( softmax( get_max_label_logits( head(features_branch) ) ) )
and `orig` must reproduce crossed_predictions.json from the features exactly (asserted).

Style directions: for every class c that has style-domain (non-real) eval samples at S,
  delta_c = mean(style features of c) - mean(real features of c)      (fit run, primary branch)
and U_k = top-k right singular vectors of the matrix of delta_c rows (uncentered SVD).
Variants (argmax over the classes seen so far = all classes at S):
  orig          engine read-out from the raw features (must reproduce saved predictions)
  proj_k        engine read-out from  f - U_k U_k^T f  (both branches, k in --ks)
  ncm           cosine nearest class centroid; centroids = mean real-domain fit features per class
  ncm_proj_k    ncm after projecting both the centroids and the features

Metrics per variant (S = final stage): final average accuracy (mean of the 10 task accuracies,
= final_average_accuracy for orig), the five group accuracies used by the plan doc
(new_current / return_current / return_past / return_classes_real / peripheral_old), the
per-task over-firing ratio and the style-magnet share (return_current errors predicted into the
task-3 return set). Across seeds: deltas vs orig (mean +- sd) and the pre-registered §9 screen
(same thresholds as §8: final >= -0.20, return_current >= +2.0 in mean and > 0 in every seed,
return_past >= -1.0).

Diagnostics (eval run, S): style score s = f . u_1 for return_current samples split into
correct / error-into-magnet / other-error, and for the real-domain samples of the same classes;
real-vs-style domain separability of the features with fit-run domain centroids; cosine
consistency of the per-class style deltas and the variance explained by U_k.

    python scripts/analyze_icon_feature_probe.py --fit results/runs/<val-exp> --eval results/runs/<test-exp> [--json out.json]
    python scripts/analyze_icon_feature_probe.py --self-test
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.external.icon.crossed_domainnet import _event_records, _read_manifest  # noqa: E402

GROUPS = ("new_current", "return_current", "return_past", "return_classes_real", "peripheral_old")
SCREEN = {"final": -0.20, "return_current": 2.0, "return_past": -1.0}
DEFAULT_KS = (1, 2, 3, 5)


# ----------------------------------------------------------------------------- math
def merged_predict(feats_primary, feats_ema, weight, bias, labels_in_head, num_classes):
    """Exactly what engine.evaluate() argmaxes at a stage where the EMA adapter exists:
    per branch head -> max over duplicate head slots per label (get_max_label_logits, sliced
    to num_classes) -> softmax; then the per-class max over the two branches."""
    slots = [np.where(labels_in_head == label)[0] for label in range(num_classes)]
    probs = []
    for f in (feats_primary, feats_ema):
        raw = torch.nn.functional.linear(torch.from_numpy(np.ascontiguousarray(f, dtype=np.float32)), weight, bias)
        red = torch.stack([raw[:, torch.from_numpy(idx)].max(dim=1).values for idx in slots], dim=1)
        probs.append(red.softmax(dim=1))
    merged = torch.stack(probs, dim=-1).max(dim=-1).values.numpy()
    return merged.argmax(axis=1), merged


def style_directions(feats, labels, domains, real_domain="real"):
    """Per-class paired deltas mean(style) - mean(real) for every class with both, and the
    uncentered SVD of the delta matrix. Returns (deltas [C', D], classes, U [D, r], singular values)."""
    deltas, classes, dom_of = [], [], []
    for c in np.unique(labels):
        m = labels == c
        real = m & (domains == real_domain)
        for dom in np.unique(domains[m & (domains != real_domain)]):
            sty = m & (domains == dom)
            if real.sum() and sty.sum():
                deltas.append(feats[sty].mean(0) - feats[real].mean(0)); classes.append(int(c)); dom_of.append(str(dom))
    deltas = np.stack(deltas).astype(np.float64)
    _, s, vt = np.linalg.svd(deltas, full_matrices=False)
    return deltas, np.array(classes), np.array(dom_of), vt.T, s


def project_out(feats, U_k):
    U_k = np.asarray(U_k, dtype=np.float64)
    f = np.asarray(feats, dtype=np.float64)
    return (f - (f @ U_k) @ U_k.T).astype(np.float32)


def class_centroids(feats, labels, num_classes):
    cent = np.zeros((num_classes, feats.shape[1]), dtype=np.float64); n = np.zeros(num_classes)
    for c in range(num_classes):
        m = labels == c
        if m.any():
            cent[c] = feats[m].mean(0); n[c] = m.sum()
    return cent, n


def ncm_predict(feats, centroids, seen):
    f = feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-12)
    c = centroids / (np.linalg.norm(centroids, axis=1, keepdims=True) + 1e-12)
    sim = f @ c.T
    sim[:, ~seen] = -np.inf
    return sim.argmax(axis=1)


def group_of(task_i, S, role, label, ret_classes):
    if task_i == S and role == "task_new":
        return "new_current"
    if task_i == S and role == "return_current":
        return "return_current"
    if role == "return_current":
        return "return_past"
    if label in ret_classes:
        return "return_classes_real"
    return "peripheral_old"


# ----------------------------------------------------------------------------- self test
def self_test():
    rng = np.random.default_rng(0)
    C, D, n = 8, 24, 40
    means = rng.normal(size=(C, D)) * 3
    style = rng.normal(size=D); style /= np.linalg.norm(style); style *= 25.0  # larger than the class-mean separation (~20) so the raw head/NCM misclassify styled samples
    W = means.astype(np.float32); b = np.zeros(C, dtype=np.float32)
    labels = np.repeat(np.arange(C), n); dom = np.array(["real"] * (C * n), dtype="<U16")  # wide enough for "clipart"
    f = means[labels] + rng.normal(size=(C * n, D)) * 0.5
    styled = np.zeros(C * n, dtype=bool); styled[rng.choice(C * n, C * n // 4, replace=False)] = True
    f[styled] += style; dom[styled] = "clipart"
    f = f.astype(np.float32)
    lih = np.arange(C)
    # merged_predict == manual computation, and with duplicate slots the max is taken
    y, merged = merged_predict(f, f, torch.from_numpy(W), torch.from_numpy(b), lih, C)
    man = torch.from_numpy(f @ W.T + b).softmax(1).numpy()
    assert np.allclose(merged, man, atol=1e-6) and np.array_equal(y, man.argmax(1))
    W2 = np.concatenate([W, W[:1]], 0); lih2 = np.concatenate([lih, [0]])
    b2 = np.concatenate([b, [1e4]]).astype(np.float32)  # class logits here are O(100), so a +1e4 bias dominates
    y2, merged2 = merged_predict(f, f, torch.from_numpy(W2), torch.from_numpy(b2), lih2, C)
    assert (y2 == 0).all() and merged2.shape == (C * n, C), "duplicate slot with +1e4 bias (logit) must win for its label"
    # EMA branch merge: per-class max of the two softmaxes
    fe = f.copy(); fe[:, :] = f[::-1]
    _, m3 = merged_predict(f, fe, torch.from_numpy(W), torch.from_numpy(b), lih, C)
    assert np.allclose(m3, np.maximum(man, torch.from_numpy(fe @ W.T + b).softmax(1).numpy()), atol=1e-6)
    # style directions recover the planted direction; projecting it out removes the style shift
    deltas, cls, doms, U, s = style_directions(f, labels, dom)
    assert len(cls) == C and set(doms) == {"clipart"}
    assert abs(abs(U[:, 0] @ (style / np.linalg.norm(style))) - 1) < 0.02, "u_1 must align with the planted style direction"
    fp = project_out(f, U[:, :1])
    u_style = style / np.linalg.norm(style)
    assert abs(fp @ U[:, 0]).max() < 1e-4, 'projection must remove the u_1 component exactly'
    gap_raw = (f[styled] @ u_style).mean() - (f[~styled] @ u_style).mean()
    gap_proj = (fp[styled] @ u_style).mean() - (fp[~styled] @ u_style).mean()
    assert gap_raw > 5.0 and abs(gap_proj) < 0.1 * gap_raw, (gap_raw, gap_proj)  # u_1 ~ planted style, so the styled/real gap along it collapses
    cent, _ = class_centroids(f[~styled], labels[~styled], C); seen = np.ones(C, dtype=bool)
    acc_raw = (ncm_predict(f[styled], cent, seen) == labels[styled]).mean()
    acc_proj = (ncm_predict(fp[styled], project_out(cent, U[:, :1]), seen) == labels[styled]).mean()
    head_raw = (merged_predict(f[styled], f[styled], torch.from_numpy(W), torch.from_numpy(b), lih, C)[0] == labels[styled]).mean()
    head_proj = (merged_predict(fp[styled], fp[styled], torch.from_numpy(W), torch.from_numpy(b), lih, C)[0] == labels[styled]).mean()
    assert acc_proj > acc_raw and head_proj > head_raw, (acc_raw, acc_proj, head_raw, head_proj)
    assert acc_proj > 0.95 and head_proj > 0.95
    # unseen classes never win under ncm
    seen2 = seen.copy(); seen2[5:] = False
    assert ncm_predict(f, cent, seen2).max() < 5
    assert group_of(9, 9, "task_new", 91, set()) == "new_current" and group_of(9, 9, "return_current", 12, {12}) == "return_current"
    assert group_of(3, 9, "return_current", 1, {12}) == "return_past" and group_of(1, 9, "task_new", 12, {12}) == "return_classes_real"
    assert group_of(0, 9, "task_new", 3, {12}) == "peripheral_old"
    print(f"self-test OK: merged read-out matches manual softmax/max (incl. duplicate slots, EMA merge); "
          f"u_1 recovers the planted style direction; projection lifts styled-sample accuracy "
          f"ncm {acc_raw:.2f}->{acc_proj:.2f}, head {head_raw:.2f}->{head_proj:.2f}")


# ----------------------------------------------------------------------------- run loading
def load_run(run_dir, task_config, recs, num_tasks):
    r = json.load(open(run_dir / "crossed_results.json"))
    pred = json.load(open(run_dir / "crossed_predictions.json"))["predictions"]
    z = np.load(run_dir / "crossed_features.npz"); ze = np.load(run_dir / "crossed_features_ema.npz")
    zl = np.load(run_dir / "crossed_logits.npz")
    S = num_tasks - 1
    feats, feats_e, saved_out, saved_pred, labels, domains, roles, task_of = [], [], [], [], [], [], [], []
    for i in range(num_tasks):
        k = f"s{S}_t{i}"
        assert len(recs[i]) == z[k].shape[0] == ze[k].shape[0] == len(pred[str(S)][str(i)]), (run_dir, k)
        feats.append(z[k]); feats_e.append(ze[k]); saved_out.append(zl[k]); saved_pred.append(np.array(pred[str(S)][str(i)]))
        labels += [int(rec["class_id"]) for rec in recs[i]]; domains += [rec["domain"] for rec in recs[i]]
        roles += [rec["role"] for rec in recs[i]]; task_of += [i] * len(recs[i])
    head = torch.load(run_dir / "final_head.pt", weights_only=True)
    lih = np.asarray(r["labels_in_head"]); num_classes = int(lih.max()) + 1
    assert saved_out[0].shape[1] == num_classes
    return dict(results=r, weight=head["weight"], bias=head["bias"], labels_in_head=lih, num_classes=num_classes,
                feats=np.concatenate(feats), feats_ema=np.concatenate(feats_e), saved_out=np.concatenate(saved_out),
                saved_pred=np.concatenate(saved_pred), labels=np.array(labels), domains=np.array(domains),
                roles=np.array(roles), task_of=np.array(task_of))


def metrics(y, run, S, cls_task, ret_classes, magnet_classes, num_tasks):
    lab = run["labels"]; acc = np.zeros(num_tasks)
    for i in range(num_tasks):
        m = run["task_of"] == i; acc[i] = 100.0 * (y[m] == lab[m]).mean()
    groups = defaultdict(lambda: [0, 0]); tp = np.zeros(num_tasks); tl = np.zeros(num_tasks); mag = [0, 0]
    for i, role, ll, yy in zip(run["task_of"], run["roles"], lab, y):
        g = group_of(int(i), S, role, int(ll), ret_classes)
        groups[g][1] += 1; groups[g][0] += int(yy == ll)
        tl[cls_task[int(ll)]] += 1; tp[cls_task[int(yy)]] += 1
        if g == "return_current" and yy != ll:
            mag[1] += 1; mag[0] += int(int(yy) in magnet_classes)
    tot = tl.sum()
    return {"final_average_accuracy": float(acc.mean()), "final_task_accuracies": acc.tolist(),
            "final_groups": {g: 100.0 * c / n for g, (c, n) in groups.items()},
            "final_overfire": [float(tp[t] / tot / (tl[t] / tot)) if tl[t] else None for t in range(num_tasks)],
            "magnet_share": {"errors": mag[1], "into_magnet": mag[0], "share": (mag[0] / mag[1]) if mag[1] else None}}


def analyse_seed(fit, ev, task_config, num_tasks, ks, magnet_classes):
    S = num_tasks - 1
    assert fit["results"]["head_row_fingerprints"] == ev["results"]["head_row_fingerprints"], "fit/eval runs must be the same trained model"
    assert np.array_equal(fit["labels_in_head"], ev["labels_in_head"])
    W, b, lih, C = ev["weight"], ev["bias"], ev["labels_in_head"], ev["num_classes"]
    cls_task = {c: t for t in range(num_tasks) for c in task_config[str(t)]["new_classes"]}
    ret_classes = set(task_config[str(S)].get("style_classes") or [])
    seen = np.zeros(C, dtype=bool); seen[[c for t in range(num_tasks) for c in task_config[str(t)]["new_classes"]]] = True
    out = {"variants": {}, "diagnostics": {}}

    # orig: reproduce the engine read-out from the features
    y, merged = merged_predict(ev["feats"], ev["feats_ema"], W, b, lih, C)
    err = float(np.abs(merged - ev["saved_out"]).max())
    assert err <= 1e-5, f"features + head do not reproduce the saved output (max abs err {err})"
    assert np.array_equal(y, ev["saved_pred"]), "orig must reproduce crossed_predictions.json"
    out["variants"]["orig"] = metrics(y, ev, S, cls_task, ret_classes, magnet_classes, num_tasks)
    assert abs(out["variants"]["orig"]["final_average_accuracy"] - ev["results"]["final_average_accuracy"]) < 1e-3  # crossed_results.json stores float32-rounded values (e.g. 78.000002)
    out["reproduction_max_abs_err"] = err

    # style directions and centroids from the fit run (primary branch)
    deltas, dcls, ddom, U, sv = style_directions(fit["feats"], fit["labels"], fit["domains"])
    cent, cent_n = class_centroids(fit["feats"][fit["domains"] == "real"], fit["labels"][fit["domains"] == "real"], C)
    assert (cent_n[seen] > 0).all(), "every seen class needs real-domain fit samples for its centroid"
    dn = deltas / np.linalg.norm(deltas, axis=1, keepdims=True)
    cosmat = dn @ dn.T; iu = np.triu_indices(len(dn), 1)
    out["diagnostics"]["style_deltas"] = {
        "classes": dcls.tolist(), "domains": ddom.tolist(), "norms": np.linalg.norm(deltas, axis=1).tolist(),
        "mean_pairwise_cos": float(cosmat[iu].mean()),
        "mean_pairwise_cos_same_domain": float(np.mean([cosmat[i, j] for i, j in zip(*iu) if ddom[i] == ddom[j]])),
        "mean_pairwise_cos_cross_domain": float(np.mean([cosmat[i, j] for i, j in zip(*iu) if ddom[i] != ddom[j]])) if len(set(ddom)) > 1 else None,
        "variance_explained_by_k": {str(k): float((sv[:k] ** 2).sum() / (sv ** 2).sum()) for k in ks},
        "mean_real_feature_norm": float(np.linalg.norm(fit["feats"][fit["domains"] == "real"], axis=1).mean()),
    }
    for k in ks:
        Uk = U[:, :k]
        yk, _ = merged_predict(project_out(ev["feats"], Uk), project_out(ev["feats_ema"], Uk), W, b, lih, C)
        out["variants"][f"proj_{k}"] = metrics(yk, ev, S, cls_task, ret_classes, magnet_classes, num_tasks)
    out["variants"]["ncm"] = metrics(ncm_predict(ev["feats"], cent, seen), ev, S, cls_task, ret_classes, magnet_classes, num_tasks)
    for k in ks:
        Uk = U[:, :k]
        out["variants"][f"ncm_proj_{k}"] = metrics(ncm_predict(project_out(ev["feats"], Uk), project_out(cent, Uk), seen),
                                                   ev, S, cls_task, ret_classes, magnet_classes, num_tasks)

    # diagnostics on the eval run: style score along u_1 for the S-stage return_current samples
    u1 = U[:, 0]; s_score = ev["feats"].astype(np.float64) @ u1
    grp = np.array([group_of(int(i), S, role, int(ll), ret_classes) for i, role, ll in zip(ev["task_of"], ev["roles"], ev["labels"])])
    rc = grp == "return_current"; correct = y == ev["labels"]; into_mag = np.isin(y, list(magnet_classes))
    same_cls_real = (ev["domains"] == "real") & np.isin(ev["labels"], list(ret_classes))
    def stat(m):
        return {"n": int(m.sum()), "mean": float(s_score[m].mean()) if m.any() else None, "sd": float(s_score[m].std(ddof=1)) if m.sum() > 1 else None}
    out["diagnostics"]["style_score_u1"] = {
        "return_current_correct": stat(rc & correct), "return_current_error_into_magnet": stat(rc & ~correct & into_mag),
        "return_current_error_other": stat(rc & ~correct & ~into_mag), "same_classes_real": stat(same_cls_real),
        "magnet_classes_real": stat((ev["domains"] == "real") & np.isin(ev["labels"], list(magnet_classes))),
        "all_real": stat(ev["domains"] == "real"), "all_style": stat(ev["domains"] != "real"),
        "sign_convention": "u_1 oriented so that mean(style deltas) . u_1 > 0",
    }
    if deltas.mean(0) @ u1 < 0:  # orient u_1 towards the style side for readability
        for v in out["diagnostics"]["style_score_u1"].values():
            if isinstance(v, dict) and v.get("mean") is not None: v["mean"] = -v["mean"]
    # domain separability: fit-run domain centroids (real vs each style domain), nearest-centroid on eval
    dom_names = sorted(set(fit["domains"])); dc = np.stack([fit["feats"][fit["domains"] == d].mean(0) for d in dom_names])
    dpred = np.array(dom_names)[np.argmin(((ev["feats"][:, None, :] - dc[None]) ** 2).sum(-1), axis=1)]
    out["diagnostics"]["domain_ncm_accuracy"] = {d: float((dpred[ev["domains"] == d] == d).mean()) for d in dom_names if (ev["domains"] == d).any()}
    out["diagnostics"]["domain_ncm_accuracy"]["overall"] = float((dpred == ev["domains"]).mean())
    # how the magnet errors move under proj_1
    y1, _ = merged_predict(project_out(ev["feats"], U[:, :1]), project_out(ev["feats_ema"], U[:, :1]), W, b, lih, C)
    m = rc & ~correct & into_mag
    out["diagnostics"]["magnet_errors_after_proj_1"] = {"n": int(m.sum()), "now_correct": int((y1[m] == ev["labels"][m]).sum()),
                                                        "still_magnet": int(np.isin(y1[m], list(magnet_classes)).sum())}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit"); ap.add_argument("--eval"); ap.add_argument("--json"); ap.add_argument("--config", default="adapter_only")
    ap.add_argument("--ks", type=int, nargs="+", default=list(DEFAULT_KS)); ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        self_test(); return
    if not (a.fit and a.eval):
        sys.exit("--fit and --eval are required")
    fit_root, ev_root = Path(a.fit), Path(a.eval)
    runs = sorted(ev_root.glob(f"seed_*/{a.config}/crossed_features.npz"))
    if not runs:
        sys.exit(f"no crossed_features.npz under {ev_root}/seed_*/{a.config}")

    def context(root):
        cfg = json.load(open(next(root.glob(f"seed_*/{a.config}/config.json"))))
        meta = Path(cfg["crossed_metadata_path"]); split = cfg["crossed_eval_split"]; num_tasks = int(cfg["num_tasks"])
        task_config = json.load(open(meta / "task_config.json"))
        limit = int(cfg.get("crossed_max_eval_per_class_domain", 0) or 0)
        recs = {t: _event_records(_read_manifest(meta / f"{split}.txt"), t, task_config[str(t)], limit) for t in range(num_tasks)}
        return task_config, num_tasks, recs, split
    task_config, num_tasks, recs_ev, split_ev = context(ev_root)
    task_config_f, num_tasks_f, recs_fit, split_fit = context(fit_root)
    assert task_config == task_config_f and num_tasks == num_tasks_f
    S = num_tasks - 1
    magnet_classes = set(task_config.get("3", {}).get("style_classes") or range(5))
    variants = ["orig"] + [f"proj_{k}" for k in a.ks] + ["ncm"] + [f"ncm_proj_{k}" for k in a.ks]
    print(f"fit: {fit_root} ({split_fit})   eval: {ev_root} ({split_ev})   in-sample: {fit_root.resolve() == ev_root.resolve()}   "
          f"tasks: {num_tasks}   config: {a.config}   seeds: {len(runs)}   magnet classes: {sorted(magnet_classes)}   ks: {a.ks}")
    results = {}
    for path in runs:
        seed = path.parent.parent.name
        ev = load_run(path.parent, task_config, recs_ev, num_tasks)
        fit = load_run(fit_root / seed / a.config, task_config, recs_fit, num_tasks)
        res = analyse_seed(fit, ev, task_config, num_tasks, a.ks, magnet_classes); results[seed] = res
        d = res["diagnostics"]
        print(f"\n=== {seed}  (orig final avg {res['variants']['orig']['final_average_accuracy']:.3f}; reproduction max abs err {res['reproduction_max_abs_err']:.1e}) ===")
        sd = d["style_deltas"]
        print(f"style deltas: {len(sd['classes'])} (class, domain) pairs, domains {sorted(set(sd['domains']))}; |delta| mean {np.mean(sd['norms']):.2f} "
              f"vs |f_real| {sd['mean_real_feature_norm']:.2f}; pairwise cos mean {sd['mean_pairwise_cos']:.2f} "
              f"(same-domain {sd['mean_pairwise_cos_same_domain']:.2f}, cross-domain {sd['mean_pairwise_cos_cross_domain']}); "
              f"var explained " + " ".join(f"k={k}:{v:.2f}" for k, v in sd["variance_explained_by_k"].items()))
        ss = d["style_score_u1"]
        print("style score f.u1: " + "  ".join(f"{k}={v['mean']:.2f}(n={v['n']})" for k, v in ss.items() if isinstance(v, dict) and v["mean"] is not None))
        print("domain ncm acc: " + "  ".join(f"{k}={v:.2f}" for k, v in d["domain_ncm_accuracy"].items()))
        me = d["magnet_errors_after_proj_1"]
        print(f"return_current errors into magnet: {me['n']}; after proj_1: {me['now_correct']} correct, {me['still_magnet']} still magnet")
        print(f"{'variant':12s} {'final':>7s} " + " ".join(f"{g[:11]:>11s}" for g in GROUPS) + f" {'magnet%':>8s} | overfire S={S} per task")
        for v in variants:
            vv = res["variants"][v]; ms = vv["magnet_share"]
            print(f"{v:12s} {vv['final_average_accuracy']:7.3f} " + " ".join(f"{vv['final_groups'].get(g, float('nan')):11.2f}" for g in GROUPS)
                  + f" {100 * ms['share'] if ms['share'] is not None else float('nan'):5.1f}/{ms['errors']:<3d}"
                  + " | " + " ".join(f"{x:.2f}" if x is not None else "  - " for x in vv["final_overfire"]))
    seeds = sorted(results)
    print(f"\n--- deltas vs orig, mean +- sd over {len(seeds)} seeds; screen: final >= {SCREEN['final']:+.2f}, "
          f"return_current >= {SCREEN['return_current']:+.1f} (every seed > 0), return_past >= {SCREEN['return_past']:+.1f} ---")
    summary = {}
    for v in variants[1:]:
        dd = {}
        for key in ("final",) + GROUPS:
            vals = []
            for s in seeds:
                o = results[s]["variants"]["orig"]; c = results[s]["variants"][v]
                vals.append((c["final_average_accuracy"] - o["final_average_accuracy"]) if key == "final"
                            else (c["final_groups"].get(key, np.nan) - o["final_groups"].get(key, np.nan)))
            dd[key] = (float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, vals)
        ok = (dd["final"][0] >= SCREEN["final"] and dd["return_current"][0] >= SCREEN["return_current"]
              and all(x > 0 for x in dd["return_current"][2]) and dd["return_past"][0] >= SCREEN["return_past"])
        summary[v] = {"deltas": {k: {"mean": m, "sd": s, "per_seed": p} for k, (m, s, p) in dd.items()}, "screen_pass": bool(ok)}
        print(f"{v:12s} " + "  ".join(f"{k[:11]} {m:+.2f}+-{s:.2f}" for k, (m, s, _) in dd.items()) + f"  -> {'SCREEN PASS' if ok else 'SCREEN FAIL'}")
    if a.json:
        json.dump({"fit": str(fit_root), "eval": str(ev_root), "seeds": results, "summary": summary, "screen": SCREEN}, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
