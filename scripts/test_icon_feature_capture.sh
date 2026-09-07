#!/usr/bin/env bash
# Verification gate for the pre-head feature capture
# (crossed_features.npz; docs/icon-style-negatives-plan-zh.md §9, feature-side
# probe round).
#
#   bash scripts/test_icon_feature_capture.sh
#
# Stage 1  compileall + CPU unit test on a tiny real VisionTransformer
#          (adapter enabled, eval mode): forward_features+forward_head
#          decomposition is bit-identical (torch.equal) to model(input);
#          forward_head(feats, pre_logits=True) has the expected shape and is
#          finite; F.linear(pre_logits, head.weight, head.bias) reproduces the
#          logits from the same decomposition bit-identically (confirms
#          head_drop is a no-op in eval and the captured tensor is exactly
#          what feeds the head); the decomposition is deterministic under
#          repeated calls (no dropout noise in eval mode).
# Stage 2  tiny 10-task smoke (4 train / 2 eval images per class-domain),
#          adapter_only, from the working tree vs the pre-change engine
#          snapshot (tmp/feature-capture-baseline, saved before the §9 edit).
#          Checks: accuracy matrix / head-row fingerprints / predictions
#          bit-identical between working tree and pre-change engine (the
#          capture is provably non-perturbing to training or eval); the
#          pre-change engine writes neither crossed_features.npz nor
#          crossed_features_ema.npz; the working tree's crossed_features.npz
#          has exactly one float32 array s<S>_t<i> (num_records x embed_dim,
#          finite) per evaluated (stage, eval task) and crossed_features_ema.npz
#          has one per (stage >= 1, eval task) (the EMA adapter only exists
#          from task 1 on) that differs from the primary-branch array;
#          self-consistency at the final stage (S = num_tasks-1, head no
#          longer changes afterwards): for each branch,
#          features @ final_head.pt['weight'].T + final_head.pt['bias'],
#          reduced across duplicate head slots via labels_in_head exactly as
#          get_max_label_logits does, then softmax, then the per-class max
#          over the two branches, reproduces the saved crossed_logits.npz to
#          <= 1e-5 (GPU vs CPU float32 rounding only) and its argmax equals
#          crossed_predictions.json exactly.  NOTE: crossed_logits.npz stores
#          exactly that merged-softmax tensor (engine.py evaluate(), the one
#          argmax is taken from), NOT raw head outputs; the §7.8 plan-doc
#          wording "原始头输出" was wrong, see plan doc §9.
#
# Training/formal experiments that rely on crossed_features.npz must not
# start until this script prints GATE PASSED.
set -euo pipefail
cd "$(dirname "$0")/.."

DATA_ROOT="data/domainnet"
BASE_ENGINE="${BASE_ENGINE:-tmp/feature-capture-baseline/engine.py}"
BASE_TREE="tmp/feature-capture-baseline-tree"
STAMP=$(date +%Y%m%d-%H%M%S)
SMOKE_DIR="results/runs/gate-feature-capture-smoke-${STAMP}"

if [[ "$(which python)" != *"/envs/cil_project/"* ]]; then
    echo "ERROR: activate the cil_project conda env first (see AGENTS.md)" >&2; exit 2
fi
[[ -f "$BASE_ENGINE" ]] || { echo "ERROR: pre-change engine $BASE_ENGINE missing" >&2; exit 2; }

echo "=== Stage 1: compile + CPU unit test ==="
python -m compileall -q src/external/icon scripts/verify_icon_group_metrics.py
python - <<'PY'
import torch, torch.nn.functional as F, sys
sys.path.insert(0, '.')
from src.external.icon.vision_transformer import VisionTransformer

torch.manual_seed(0)
C = 12
m = VisionTransformer(img_size=32, patch_size=8, embed_dim=16, depth=2, num_heads=2, num_classes=C, adapt_blocks=[0, 1])
m.eval()
x = torch.randn(6, 3, 32, 32)

out_ref = m(x)
feats = m.forward_features(x)
out = m.forward_head(feats)
assert torch.equal(out, out_ref), 'decomposition must be bit-identical to model(input)'

pre = m.forward_head(feats, pre_logits=True)
assert pre.shape == (6, m.embed_dim), pre.shape
assert torch.isfinite(pre).all()

relogit = F.linear(pre, m.head.weight, m.head.bias)
assert torch.equal(relogit, out), 'F.linear(pre_logits, head.weight, head.bias) must reproduce the logits exactly'
assert torch.equal(relogit, m.head(pre)), 'm.head(pre) must equal F.linear with the same weight/bias'

pre2 = m.forward_head(m.forward_features(x), pre_logits=True)
assert torch.equal(pre, pre2), 'forward_features/forward_head must be deterministic in eval mode'
print('unit: forward_features+forward_head decomposition OK, pre_logits reproduces logits via F.linear')
PY

echo
echo "=== Stage 2: tiny 10-task smoke -> $SMOKE_DIR ==="
rm -rf "$BASE_TREE"; mkdir -p "$BASE_TREE"
cp -r src "$BASE_TREE/src"; find "$BASE_TREE" -name __pycache__ -type d -exec rm -rf {} +
cp "$BASE_ENGINE" "$BASE_TREE/src/external/icon/engine.py"
ln -s "$PWD/data" "$BASE_TREE/data"
echo "pre-change tree: $BASE_TREE; files differing from working tree:"
diff -rq src/external/icon "$BASE_TREE/src/external/icon" -x __pycache__ | sed 's/^/    /' || true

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

SMOKE_ARGS=(--crossed-eval-split val --seed 1 --epochs 4 --batch-size 32 --num_tasks 10
            --crossed-max-train-per-class-domain 4 --crossed-max-eval-per-class-domain 2)
FAIL=0
run_cfg "$SMOKE_DIR/current/adapter_only"   0 . "${SMOKE_ARGS[@]}" & P0=$!
run_cfg "$SMOKE_DIR/reference/adapter_only" 1 "$PWD/$BASE_TREE" "${SMOKE_ARGS[@]}" & P1=$!
wait $P0 || { echo "current smoke FAILED (see $SMOKE_DIR/current/adapter_only/stdout.log)"; FAIL=1; }
wait $P1 || { echo "reference smoke FAILED (see $SMOKE_DIR/reference/adapter_only/stdout.log)"; FAIL=1; }
[[ $FAIL -eq 0 ]] || exit 1

for d in current/adapter_only reference/adapter_only; do
    u=$(grep -c "Unfreezing adapter" "$SMOKE_DIR/$d/stdout.log" || true)
    [[ "$u" == "9" ]] || { echo "FAILED: $d Unfreezing=$u (expected 9)"; exit 1; }
    grep -q "Traceback" "$SMOKE_DIR/$d/stdout.log" && { echo "FAILED: Traceback in $d"; exit 1; }
done

python scripts/verify_icon_group_metrics.py --check-internal "$SMOKE_DIR/current" --compare "$SMOKE_DIR/current" "$SMOKE_DIR/reference"

python - "$SMOKE_DIR" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])

def load(rel):
    return json.load(open(root / rel / 'crossed_results.json'))

cur = load('current/adapter_only')
ref = load('reference/adapter_only')
assert cur['final_average_accuracy'] == ref['final_average_accuracy'], \
    (cur['final_average_accuracy'], ref['final_average_accuracy'])
assert cur['accuracy_matrix'] == ref['accuracy_matrix'], 'accuracy matrices must be bit-identical'
assert cur['head_row_fingerprints'] == ref['head_row_fingerprints'], \
    'head fingerprints must be bit-identical (feature capture must not perturb training)'
preds_cur = json.load(open(root / 'current/adapter_only/crossed_predictions.json'))['predictions']
preds_ref = json.load(open(root / 'reference/adapter_only/crossed_predictions.json'))['predictions']
assert preds_cur == preds_ref, 'predictions must be bit-identical'
print('bit-identity vs pre-change engine OK: accuracy matrix, head fingerprints, predictions all identical')

import numpy as np
assert not (root / 'reference/adapter_only/crossed_features.npz').exists(), \
    'pre-change engine must not write crossed_features.npz'
z = np.load(root / 'current/adapter_only/crossed_features.npz')
num_tasks = 10
expected = {f's{S}_t{i}' for S in range(num_tasks) for i in range(S + 1)}
assert set(z.files) == expected, sorted(set(z.files) ^ expected)
for S in range(num_tasks):
    for e in cur['group_records'][str(S)]:
        arr = z[f"s{S}_t{e['eval_task']}"]
        assert arr.dtype == np.float32
        assert arr.shape[0] == e['num_records'], (S, e['eval_task'], arr.shape)
        assert np.isfinite(arr).all(), (S, e['eval_task'])
print('crossed_features.npz OK: complete per (stage, eval task), finite, num_records matches')

import torch, torch.nn.functional as F
ze = np.load(root / 'current/adapter_only/crossed_features_ema.npz')
assert not (root / 'reference/adapter_only/crossed_features_ema.npz').exists(), \
    'pre-change engine must not write crossed_features_ema.npz'
expected_ema = {f's{S}_t{i}' for S in range(1, num_tasks) for i in range(S + 1)}  # EMA adapter exists from task 1 on
assert set(ze.files) == expected_ema, sorted(set(ze.files) ^ expected_ema)
for k in ze.files:
    assert ze[k].dtype == np.float32 and ze[k].shape == z[k].shape, (k, ze[k].shape, z[k].shape)
    assert np.isfinite(ze[k]).all(), k
    assert not np.array_equal(ze[k], z[k]), f'{k}: EMA-branch features identical to primary-branch features'
print('crossed_features_ema.npz OK: one array per (stage>=1, eval task), finite, same shape as primary, differs from primary')

saved = torch.load(root / 'current/adapter_only/final_head.pt', weights_only=True)
weight, bias = saved['weight'], saved['bias']
last = num_tasks - 1
zl = np.load(root / 'current/adapter_only/crossed_logits.npz')
# crossed_logits.npz stores the tensor evaluate() takes its argmax from: for each
# branch (primary adapter, EMA adapter; shared head) get_max_label_logits (max over
# duplicate head slots per label via labels_in_head, sliced to num_classes), then
# softmax, then the per-class max over the two branches (engine.py evaluate()).
labels_in_head = np.asarray(cur['labels_in_head'])
num_classes = int(labels_in_head.max()) + 1
slots = [torch.from_numpy(np.where(labels_in_head == label)[0]) for label in range(num_classes)]
def branch_probs(feats):
    raw = F.linear(torch.from_numpy(feats), weight, bias)
    red = torch.stack([raw[:, idx].max(dim=1).values for idx in slots], dim=1)
    return red.softmax(dim=1)
worst = 0.0; worst_primary_only = 0.0
for i in range(num_tasks):
    p = branch_probs(z[f's{last}_t{i}']); e = branch_probs(ze[f's{last}_t{i}'])
    merged = torch.stack([p, e], dim=-1).max(dim=-1).values.numpy()
    ref = zl[f's{last}_t{i}']
    assert merged.shape == ref.shape, (merged.shape, ref.shape)
    err = float(np.abs(merged - ref).max()); worst = max(worst, err)
    worst_primary_only = max(worst_primary_only, float(np.abs(p.numpy() - ref).max()))
    assert err <= 1e-5, f'final-stage self-consistency failed at eval task {i}: max |merged softmax - saved| = {err}'
    saved_pred = np.array(preds_cur[str(last)][str(i)])
    assert np.array_equal(merged.argmax(axis=1), saved_pred), \
        f'final-stage argmax mismatch at eval task {i}: {(merged.argmax(axis=1) != saved_pred).sum()} records'
print(f'self-consistency OK at S={last}: max(softmax(primary), softmax(EMA)) from features + final head '
      f'reproduces crossed_logits.npz (max abs err {worst:.2e}; primary branch alone would be off by {worst_primary_only:.2e}) '
      f'and its argmax equals crossed_predictions.json')
PY
rm -rf "$BASE_TREE"

echo
echo "GATE PASSED"
