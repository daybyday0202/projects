#!/usr/bin/env bash
# Verification gate for the style-negative unmasking flag
# (--crossed-style-negatives {none,magnet,all_old}; docs/icon-style-negatives-plan-zh.md).
#
#   bash scripts/test_icon_style_negatives.sh          # stage 1+2 (~10 min, 2 GPUs)
#   bash scripts/test_icon_style_negatives.sh --full   # + stage 3 (~17 min more)
#
# Stage 1  compileall + CPU unit tests
#          a) Engine.crossed_style_negative_logits: identity when nothing to
#             unmask; only returning-class rows change; exactly the negative
#             columns are restored; loss finite; masked heads get zero gradient
#          b) Engine._crossed_prepare_style_negatives on the real
#             task_config.json: magnet is inactive at task 3 and unmasks
#             0-4 / 5-9 / 0-9 at tasks 5 / 7 / 9; all_old unmasks every old
#             class at tasks 3, 5, 7, 9; drift-free tasks are inactive
#          c) detached variant (--crossed-style-negatives-detach-old-heads) on a
#             tiny real VisionTransformer: crossed_detached_head_forward equals
#             model(input) op-for-op; with negatives restored from the detached
#             logits the old heads get exactly zero gradient, the loss value and
#             the adapter gradient are the same as the non-detached variant, and
#             differ from the plain mask; head_row_fingerprints is row-exact
#          d) head_row_norms: per-row L2 norm / bias match torch.norm exactly;
#             editing one row changes only that row (diagnostic, plan doc §7.5)
#          e) scripts/analyze_icon_logit_rescoring.py --self-test: the cosine
#             re-scoring equals a direct cosine argmax, unseen rows are never
#             predicted, scaling a head row is invisible to it (plan doc §7.8)
# Stage 2  tiny 10-task smoke (4 train / 2 eval images per class-domain):
#            none, magnet, all_old, magnet+detach, all_old+detach from the
#            working tree, plus `none` run with the pre-change engine.py
#            (tmp/style-neg-baseline/engine.py, saved before the edit) in a
#            copy of the tree.
#          Checks: all runs finish with Unfreezing 9/9; counters fire on
#          exactly the expected tasks; working-tree `none` is bit-identical to
#          the pre-change engine (verify_icon_group_metrics.py --compare);
#          head-row fingerprints: classes 15-29 (trained before any negative is
#          active) are bit-identical between none and all_old+detach and
#          classes 15-49 between none and magnet+detach, while all_old without
#          detach changes classes 15-29 (Adam is element-wise, wd=0, so a row
#          with an identical gradient history stays identical).
#          head-row norms (§7.5 diagnostic): head_row_norms_by_task has one
#          entry per task with 100 finite values; final_head.pt exists and its
#          row fingerprints equal head_row_fingerprints in crossed_results.json;
#          rows that are fingerprint-identical between runs have identical norms.
#          eval logits (§7.8 diagnostic): crossed_logits.npz has exactly one
#          float32 array s<S>_t<i> (num_records x 100, finite) per evaluated
#          (stage, eval task); its argmax equals crossed_predictions.json
#          exactly; the pre-change engine writes no such file; the re-scoring
#          analyzer runs on the smoke and reproduces the json accuracies.
# Stage 3  --full: scripts/test_icon_group_metrics.sh --full (8-task
#          adapter_cast_ic bit-identity against commit REF_REV, per AGENTS.md).
#
# Training with the flag must not start until this script prints GATE PASSED.
set -euo pipefail
cd "$(dirname "$0")/.."

DATA_ROOT="data/domainnet"
BASE_ENGINE="${BASE_ENGINE:-tmp/style-neg-baseline/engine.py}"
BASE_TREE="tmp/style-neg-baseline-tree"
STAMP=$(date +%Y%m%d-%H%M%S)
SMOKE_DIR="results/runs/gate-style-negatives-smoke-${STAMP}"
FULL=0
[[ "${1:-}" == "--full" ]] && FULL=1

if [[ "$(which python)" != *"/envs/cil_project/"* ]]; then
    echo "ERROR: activate the cil_project conda env first (see AGENTS.md)" >&2; exit 2
fi
[[ -f "$BASE_ENGINE" ]] || { echo "ERROR: pre-change engine $BASE_ENGINE missing" >&2; exit 2; }

echo "=== Stage 1: compile + CPU unit tests ==="
python -m compileall -q src/external/icon scripts/analyze_icon_pilot.py scripts/analyze_icon_confusion.py scripts/verify_icon_group_metrics.py
python - <<'PY'
import json, sys, torch
sys.path.insert(0, '.')
from src.external.icon.engine import Engine
torch.manual_seed(0)
f = Engine.crossed_style_negative_logits

# --- a) tensor helper -------------------------------------------------------
C = 12
output = torch.randn(6, C)
mask = [8, 9, 10, 11, 0, 1]                   # "current task": new 8-11, returning 0-1
not_mask = torch.tensor(sorted(set(range(C)) - set(mask)))
logits = output.index_fill(1, not_mask, float('-inf'))
target = torch.tensor([8, 0, 9, 1, 11, 0])
tgt = torch.tensor([0, 1]); neg = torch.tensor([2, 3, 4])
empty = torch.tensor([], dtype=torch.int64)

l, n = f(output, logits, target, empty, neg); assert n == 0 and l is logits
l, n = f(output, logits, target, tgt, empty); assert n == 0 and l is logits
l, n = f(output, logits, torch.tensor([8, 9, 10]), tgt, neg); assert n == 0 and l is logits
l, n = f(output, logits, target, tgt, neg)
assert n == 3, n
new_rows = torch.tensor([0, 2, 4]); ret_rows = torch.tensor([1, 3, 5])
assert torch.equal(l[new_rows], logits[new_rows]), 'new-class rows must be untouched'
assert torch.equal(l[ret_rows][:, neg], output[ret_rows][:, neg]), 'negatives restored'
other = torch.tensor([5, 6, 7])
assert torch.isinf(l[ret_rows][:, other]).all(), 'non-negative old columns stay masked'
assert torch.equal(l[:, mask], logits[:, mask]), 'allowed columns unchanged'
assert torch.isfinite(torch.nn.functional.cross_entropy(l, target)), 'loss finite'
assert torch.equal(logits, output.index_fill(1, not_mask, float('-inf'))), 'inputs not modified'

# gradient: heads outside mask+negatives must get exactly zero gradient
head = torch.nn.Linear(4, C); x = torch.randn(6, 4)
out = head(x); lg = out.index_fill(1, not_mask, float('-inf'))
lg, _ = f(out, lg, target, tgt, neg)
torch.nn.functional.cross_entropy(lg, target).backward()
g = head.weight.grad.abs().sum(1)
assert (g[other] == 0).all(), 'masked heads must receive no gradient'
assert (g[neg] > 0).all(), 'unmasked negatives must receive gradient'
assert (g[torch.tensor(mask)] > 0).all()
print('unit a) tensor helper OK')

# --- b) per-task negative sets on the real task_config ---------------------
cfg = json.load(open('data/domainnet/metadata/controlled/task_config.json'))
T = 10
class_mask = [sorted(set(cfg[str(t)]['new_classes']) | set(cfg[str(t)].get('style_classes') or [])) for t in range(T)]
class DS: pass
class DL: pass
def loader(t):
    dl = DL(); ds = DS(); dl.dataset = ds
    ds.records = [{'class_id': c, 'domain': 'real', 'role': 'task_new'} for c in cfg[str(t)]['new_classes']]
    ds.records += [{'class_id': c, 'domain': cfg[str(t)].get('style_domain') or 'x', 'role': 'return_current'}
                   for c in (cfg[str(t)].get('style_classes') or [])]
    return dl
def simulate(mode):
    e = Engine.__new__(Engine)
    e.class_mask = class_mask; e.crossed_style_negatives = mode
    e.crossed_style_exposed_classes = set(); e.crossed_style_negative_sets = {}
    sets = {}
    for t in range(T):
        e._crossed_prepare_style_negatives(loader(t), t, torch.device('cpu'))
        sets[t] = (e.crossed_style_negative_targets, e.crossed_style_negative_classes,
                   e._crossed_style_negative_tensors is not None)
        e.crossed_style_exposed_classes.update(e.crossed_style_negative_targets)   # post_train_task
    return sets
m = simulate('magnet')
for t in (0, 1, 2, 4, 6, 8): assert m[t] == ([], m[t][1], False), (t, m[t])
assert m[3] == ([0, 1, 2, 3, 4], [], False), m[3]
assert m[5] == ([5, 6, 7, 8, 9], [0, 1, 2, 3, 4], True), m[5]
assert m[7] == ([0, 1, 2, 3, 4], [5, 6, 7, 8, 9], True), m[7]
assert m[9] == ([10, 11, 12, 13, 14], list(range(10)), True), m[9]
a = simulate('all_old')
for t in (0, 1, 2, 4, 6, 8): assert a[t][2] is False
assert a[3] == ([0, 1, 2, 3, 4], list(range(5, 30)), True), a[3]
assert a[5] == ([5, 6, 7, 8, 9], list(range(0, 5)) + list(range(10, 50)), True), a[5]
assert a[7] == ([0, 1, 2, 3, 4], list(range(5, 70)), True), a[7]
assert a[9] == ([10, 11, 12, 13, 14], list(range(0, 10)) + list(range(15, 90)), True), a[9]
print('unit b) per-task negative sets OK')

# --- c) detached old-head variant on a tiny real ViT --------------------------
import torch.nn.functional as F
from src.external.icon.vision_transformer import VisionTransformer
torch.manual_seed(0)
mask = [8, 9, 10, 11, 0, 1]
not_mask = torch.tensor(sorted(set(range(C)) - set(mask)))
target = torch.tensor([8, 0, 9, 1, 11, 0])
tgt = torch.tensor([0, 1]); neg = torch.tensor([2, 3, 4]); other = torch.tensor([5, 6, 7])

m = VisionTransformer(img_size=32, patch_size=8, embed_dim=16, depth=2, num_heads=2, num_classes=C, adapt_blocks=[0, 1])
for n, p in m.named_parameters():
    p.requires_grad = ('adapter' in n) or n.startswith('head.')
adapter_params = [p for n, p in m.named_parameters() if 'adapter' in n]
assert adapter_params, 'tiny ViT has no adapter parameters'
m.train()
x = torch.randn(6, 3, 32, 32)

# forward equivalence: same values as model(input), detached copy carries no head grad path
out_ref = m(x)
out, det = Engine.crossed_detached_head_forward(m, x)
assert torch.equal(out, out_ref), 'output must equal model(input) op-for-op'
assert torch.equal(det, out_ref), 'detached logits must have the same values'

def adapter_grads():
    return torch.cat([p.grad.flatten().clone() for p in adapter_params])

# (1) detached variant
lg, n = f(det, out.index_fill(1, not_mask, float('-inf')), target, tgt, neg); assert n == 3
loss_detach = F.cross_entropy(lg, target); loss_detach.backward()
gw = m.head.weight.grad.abs().sum(1); gb = m.head.bias.grad.abs()
assert (gw[neg] == 0).all() and (gb[neg] == 0).all(), 'detached old heads must get exactly zero gradient'
assert (gw[other] == 0).all(), 'masked heads unchanged'
assert (gw[torch.tensor(mask)] > 0).all(), 'current-task heads still train'
g_detach = adapter_grads(); assert g_detach.abs().sum() > 0
m.zero_grad()

# (2) non-detached variant (the screened one): same loss value, same adapter gradient, old heads move
out2, _ = Engine.crossed_detached_head_forward(m, x)
lg2, _ = f(out2, out2.index_fill(1, not_mask, float('-inf')), target, tgt, neg)
loss_full = F.cross_entropy(lg2, target); loss_full.backward()
assert torch.equal(loss_full.detach(), loss_detach.detach()), 'loss value must not depend on detaching'
assert (m.head.weight.grad.abs().sum(1)[neg] > 0).all(), 'without detach the old heads receive gradient'
g_full = adapter_grads()
assert torch.allclose(g_detach, g_full, rtol=0, atol=1e-7), f'adapter grads must match: max diff {(g_detach-g_full).abs().max()}'
m.zero_grad()

# (3) plain mask (baseline): adapter gradient differs, i.e. the negatives do reach the features
out3 = m(x)
F.cross_entropy(out3.index_fill(1, not_mask, float('-inf')), target).backward()
g_base = adapter_grads()
assert not torch.allclose(g_detach, g_base, rtol=0, atol=1e-6), 'negatives must change the feature gradient'
m.zero_grad()

# (4) fingerprints: exact per-row identity
fp1 = Engine.head_row_fingerprints(m.head)
assert len(fp1) == C and len(set(fp1)) == C
with torch.no_grad():
    m.head.weight[3, 0] += 1e-3
fp2 = Engine.head_row_fingerprints(m.head)
assert [i for i in range(C) if fp1[i] != fp2[i]] == [3], 'only the edited row may change'
h2 = torch.nn.Linear(16, C); h2.load_state_dict(m.head.state_dict())
assert Engine.head_row_fingerprints(h2) == fp2, 'equal heads -> equal fingerprints'
# (5) head_row_norms: exact per-row norms, only the edited row changes
n1 = Engine.head_row_norms(m.head)
assert len(n1['weight_norm']) == C and len(n1['bias']) == C
ref_norm = m.head.weight.detach().float().norm(dim=1)
assert all(abs(a - float(b)) == 0.0 for a, b in zip(n1['weight_norm'], ref_norm.tolist())), 'norms must equal torch.norm exactly'
assert all(a == float(b) for a, b in zip(n1['bias'], m.head.bias.detach().float().tolist()))
with torch.no_grad():
    m.head.weight[5] *= 2.0
n2 = Engine.head_row_norms(m.head)
assert [i for i in range(C) if n1['weight_norm'][i] != n2['weight_norm'][i]] == [5], 'only the scaled row may change'
assert abs(n2['weight_norm'][5] - 2.0 * n1['weight_norm'][5]) < 1e-5 * n2['weight_norm'][5]
assert n1['bias'] == n2['bias']
print('unit d) head_row_norms OK')
print('unit c) detached old-head variant OK  (adapter-grad max diff detach vs full: %.2e)' % (g_detach-g_full).abs().max())
PY
python scripts/analyze_icon_logit_rescoring.py --self-test

run_cfg() {
    # run_cfg <out_dir> <gpu> <src_root> <extra args...>
    local out="$PWD/$1" gpu=$2 src=$3; shift 3
    mkdir -p "$out"
    (
        cd "$src"
        CUDA_VISIBLE_DEVICES=$gpu python -m src.external.icon.main \
            --crossed-metadata-path "$DATA_ROOT/metadata/controlled" \
            --crossed-image-base-path "$DATA_ROOT/images" \
            --output_dir "$out" --versatile_inc "$@" \
            > "$out/stdout.log" 2>&1
    )
}

echo
echo "=== Stage 2: tiny 10-task smoke -> $SMOKE_DIR ==="
rm -rf "$BASE_TREE"; mkdir -p "$BASE_TREE"
cp -r src "$BASE_TREE/src"; find "$BASE_TREE" -name __pycache__ -type d -exec rm -rf {} +
cp "$BASE_ENGINE" "$BASE_TREE/src/external/icon/engine.py"
ln -s "$PWD/data" "$BASE_TREE/data"
echo "pre-change tree: $BASE_TREE; files differing from working tree:"
diff -rq src/external/icon "$BASE_TREE/src/external/icon" -x __pycache__ | sed 's/^/    /' || true

SMOKE_ARGS=(--crossed-eval-split val --seed 1 --epochs 4 --batch-size 32 --num_tasks 10
            --crossed-max-train-per-class-domain 4 --crossed-max-eval-per-class-domain 2)
FAIL=0
run_cfg "$SMOKE_DIR/current/adapter_only"        0 . "${SMOKE_ARGS[@]}" & P0=$!
run_cfg "$SMOKE_DIR/magnet/seed_1/adapter_only_neg_magnet" 1 . "${SMOKE_ARGS[@]}" --crossed-style-negatives magnet & P1=$!
wait $P0 || { echo "none smoke FAILED (see $SMOKE_DIR/current/adapter_only/stdout.log)"; FAIL=1; }
wait $P1 || { echo "magnet smoke FAILED (see $SMOKE_DIR/magnet/seed_1/adapter_only_neg_magnet/stdout.log)"; FAIL=1; }
[[ $FAIL -eq 0 ]] || exit 1
run_cfg "$SMOKE_DIR/all_old/adapter_only_neg_all_old" 0 . "${SMOKE_ARGS[@]}" --crossed-style-negatives all_old & P0=$!
run_cfg "$SMOKE_DIR/reference/adapter_only"           1 "$PWD/$BASE_TREE" "${SMOKE_ARGS[@]}" & P1=$!
wait $P0 || { echo "all_old smoke FAILED (see $SMOKE_DIR/all_old/adapter_only_neg_all_old/stdout.log)"; FAIL=1; }
wait $P1 || { echo "pre-change reference smoke FAILED (see $SMOKE_DIR/reference/adapter_only/stdout.log)"; FAIL=1; }
[[ $FAIL -eq 0 ]] || exit 1
run_cfg "$SMOKE_DIR/magnet_detach/adapter_only_neg_magnet_detach"   0 . "${SMOKE_ARGS[@]}" --crossed-style-negatives magnet  --crossed-style-negatives-detach-old-heads & P0=$!
run_cfg "$SMOKE_DIR/all_old_detach/adapter_only_neg_all_old_detach" 1 . "${SMOKE_ARGS[@]}" --crossed-style-negatives all_old --crossed-style-negatives-detach-old-heads & P1=$!
wait $P0 || { echo "magnet+detach smoke FAILED (see $SMOKE_DIR/magnet_detach/adapter_only_neg_magnet_detach/stdout.log)"; FAIL=1; }
wait $P1 || { echo "all_old+detach smoke FAILED (see $SMOKE_DIR/all_old_detach/adapter_only_neg_all_old_detach/stdout.log)"; FAIL=1; }
[[ $FAIL -eq 0 ]] || exit 1

for d in current/adapter_only magnet/seed_1/adapter_only_neg_magnet all_old/adapter_only_neg_all_old reference/adapter_only \
         magnet_detach/adapter_only_neg_magnet_detach all_old_detach/adapter_only_neg_all_old_detach; do
    u=$(grep -c "Unfreezing adapter" "$SMOKE_DIR/$d/stdout.log" || true)
    [[ "$u" == "9" ]] || { echo "FAILED: $d Unfreezing=$u (expected 9)"; exit 1; }
    grep -q "Traceback" "$SMOKE_DIR/$d/stdout.log" && { echo "FAILED: Traceback in $d"; exit 1; }
done
python - "$SMOKE_DIR" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
def load(rel): return json.load(open(root / rel / 'crossed_results.json'))
none = load('current/adapter_only'); ref = load('reference/adapter_only')
mag = load('magnet/seed_1/adapter_only_neg_magnet'); allo = load('all_old/adapter_only_neg_all_old')
assert none['style_negatives_mode'] == 'none' and none['style_negative_batches'] == 0 and none['style_negative_tasks'] == []
assert 'style_negatives_mode' not in ref, 'reference must be the pre-change engine'
assert mag['style_negatives_mode'] == 'magnet' and mag['style_negative_tasks'] == [5, 7, 9], mag['style_negative_tasks']
assert allo['style_negatives_mode'] == 'all_old' and allo['style_negative_tasks'] == [3, 5, 7, 9], allo['style_negative_tasks']
assert mag['style_negative_batches'] > 0 and allo['style_negative_batches'] > mag['style_negative_batches']
assert mag['style_negative_sets']['9'] == {'targets': [10, 11, 12, 13, 14], 'negatives': list(range(10))}
assert allo['style_negative_sets']['3'] == {'targets': [0, 1, 2, 3, 4], 'negatives': list(range(5, 30))}
magd = load('magnet_detach/adapter_only_neg_magnet_detach'); allod = load('all_old_detach/adapter_only_neg_all_old_detach')
for r in (none, mag, allo, magd, allod):
    assert r['final_head_node_count'] == 100 and len(r['accuracy_matrix']) == 10
    assert len(r['head_row_fingerprints']) == 100
for r in (none, mag, allo):
    assert r['style_negatives_detach_old_heads'] is False and r['style_negative_detached_batches'] == 0
for r, ref in ((magd, mag), (allod, allo)):
    assert r['style_negatives_detach_old_heads'] is True
    assert r['style_negatives_mode'] == ref['style_negatives_mode']
    assert r['style_negative_tasks'] == ref['style_negative_tasks'], (r['style_negative_tasks'], ref['style_negative_tasks'])
    assert r['style_negative_sets'] == ref['style_negative_sets']
    assert r['style_negative_batches'] == ref['style_negative_batches'] == r['style_negative_detached_batches'], \
        (r['style_negative_batches'], ref['style_negative_batches'], r['style_negative_detached_batches'])
print('smoke counters OK: magnet batches', mag['style_negative_batches'], 'all_old batches', allo['style_negative_batches'],
      '(detach runs: same tasks/sets/batch counts, all batches detached)')

# head-row invariant: detached negatives never move an old head
def same_rows(a, b, rows):
    return [c for c in rows if a['head_row_fingerprints'][c] == b['head_row_fingerprints'][c]]
rows_a = list(range(15, 30)); rows_m = list(range(15, 50))
assert same_rows(none, allod, rows_a) == rows_a, 'all_old+detach must leave classes 15-29 bit-identical to none'
assert same_rows(none, magd, rows_m) == rows_m, 'magnet+detach must leave classes 15-49 bit-identical to none'
assert same_rows(none, mag, rows_m) == rows_m, 'magnet (non-detach) never unmasks 15-49, they must match too'
changed = [c for c in rows_a if c not in same_rows(none, allo, rows_a)]
assert len(changed) == len(rows_a), f'all_old without detach must move classes 15-29 (moved: {changed})'
assert same_rows(none, allod, [0, 1, 2, 3, 4]) == [], 'return classes 0-4 (task 3) must differ under all_old+detach'
print('head-row fingerprints OK: detached runs keep pre-negative heads bit-identical')

# head-row norms (§7.5 diagnostic): complete per task, consistent with the saved head and the fingerprints
import math, torch
sys.path.insert(0, '.')
from src.external.icon.engine import Engine
dirs = {'none': 'current/adapter_only', 'magnet': 'magnet/seed_1/adapter_only_neg_magnet', 'all_old': 'all_old/adapter_only_neg_all_old',
        'magnet+detach': 'magnet_detach/adapter_only_neg_magnet_detach', 'all_old+detach': 'all_old_detach/adapter_only_neg_all_old_detach'}
for name, rel in dirs.items():
    r = load(rel)
    norms = r['head_row_norms_by_task']
    assert sorted(norms, key=int) == [str(t) for t in range(10)], (name, sorted(norms))
    for t, entry in norms.items():
        assert len(entry['weight_norm']) == 100 and len(entry['bias']) == 100, (name, t)
        assert all(math.isfinite(v) and v > 0 for v in entry['weight_norm']), (name, t)
        assert all(math.isfinite(v) for v in entry['bias']), (name, t)
    saved = torch.load(root / rel / 'final_head.pt')
    head = torch.nn.Linear(saved['weight'].shape[1], saved['weight'].shape[0], dtype=saved['weight'].dtype)
    with torch.no_grad():
        head.weight.copy_(saved['weight']); head.bias.copy_(saved['bias'])
    assert Engine.head_row_fingerprints(head) == r['head_row_fingerprints'], f'{name}: final_head.pt does not match the json fingerprints'
    assert Engine.head_row_norms(head) == norms['9'], f'{name}: final_head.pt norms differ from task-9 norms'
assert 'head_row_norms_by_task' not in load('reference/adapter_only'), 'reference must be the pre-change engine'
for c in rows_a:
    assert none['head_row_norms_by_task']['9']['weight_norm'][c] == allod['head_row_norms_by_task']['9']['weight_norm'][c], c
    assert none['head_row_norms_by_task']['9']['bias'][c] == allod['head_row_norms_by_task']['9']['bias'][c], c
# rows 30-99 are untrained (still init) at task 2 in every run -> identical norms across runs at that stage
for name, rel in dirs.items():
    r = load(rel)
    assert r['head_row_norms_by_task']['2']['weight_norm'][30:] == none['head_row_norms_by_task']['2']['weight_norm'][30:], name
print('head-row norms OK: per-task norms complete, final_head.pt matches fingerprints, identical rows have identical norms')

# eval logits (§7.8 diagnostic): complete, finite, argmax reproduces the saved predictions
import numpy as np
for name, rel in dirs.items():
    r = load(rel)
    preds = json.load(open(root / rel / 'crossed_predictions.json'))['predictions']
    z = np.load(root / rel / 'crossed_logits.npz')
    expected = {f's{S}_t{i}' for S in range(10) for i in range(S + 1)}
    assert set(z.files) == expected, (name, sorted(set(z.files) ^ expected))
    for S in range(10):
        for e in r['group_records'][str(S)]:
            arr = z[f"s{S}_t{e['eval_task']}"]
            assert arr.dtype == np.float32 and arr.shape == (e['num_records'], 100), (name, S, e['eval_task'], arr.shape)
            assert np.isfinite(arr).all(), (name, S, e['eval_task'])
            assert arr.argmax(axis=1).tolist() == preds[str(S)][str(e['eval_task'])], f'{name}: logits argmax != saved predictions at S={S} i={e["eval_task"]}'
assert not (root / 'reference/adapter_only/crossed_logits.npz').exists(), 'reference must be the pre-change engine'
print('eval logits OK: complete per (stage, eval task), finite, argmax equals saved predictions')

for name, r in (('magnet', mag), ('all_old', allo), ('magnet+detach', magd), ('all_old+detach', allod)):
    drop = none['final_average_accuracy'] - r['final_average_accuracy']
    flag = '   <-- WARN: >10 points below none on the smoke; explain before any formal run' if drop > 10 else ''
    print(f"  {name:15s} final avg acc {r['final_average_accuracy']:.2f} (none {none['final_average_accuracy']:.2f}; tiny data, informational){flag}")
PY
python scripts/verify_icon_group_metrics.py --check-internal "$SMOKE_DIR/current" --compare "$SMOKE_DIR/current" "$SMOKE_DIR/reference"
python scripts/analyze_icon_pilot.py "$SMOKE_DIR/magnet" > "$SMOKE_DIR/magnet/analysis.txt"
python scripts/analyze_icon_confusion.py "$SMOKE_DIR/magnet" > "$SMOKE_DIR/magnet/confusion.txt"
echo "analyzers ran on the magnet smoke (config dir name adapter_only_neg_magnet discovered)"
python scripts/analyze_icon_logit_rescoring.py "$SMOKE_DIR/magnet" > "$SMOKE_DIR/magnet/rescoring.txt"
grep -q "^orig " "$SMOKE_DIR/magnet/rescoring.txt" || { echo "FAILED: logit re-scoring analyzer produced no table (see $SMOKE_DIR/magnet/rescoring.txt)"; exit 1; }
echo "logit re-scoring analyzer ran on the magnet smoke (orig reproduces json accuracies)"
rm -rf "$BASE_TREE"

if [[ $FULL -eq 1 ]]; then
    echo
    echo "=== Stage 3: scripts/test_icon_group_metrics.sh --full ==="
    bash scripts/test_icon_group_metrics.sh --full
fi

echo
echo "GATE PASSED"
