#!/usr/bin/env bash
# Verification gate for the crossed-stream group-metric change.
#
#   bash scripts/test_icon_group_metrics.sh          # stage 1+2 (~3 min, GPU)
#   bash scripts/test_icon_group_metrics.sh --full   # + stage 3 (~17 min, 2 GPUs)
#
# Stage 1  compileall + CPU unit check of the summary logic
# Stage 2  tiny 4-task smoke (4 train / 2 eval images per class-domain) for
#          adapter_only and adapter_cast_ic; internal consistency check
# Stage 3  full 8-task adapter_cast_ic, run side by side from
#            GPU0: the working tree (code under test)
#            GPU1: a worktree of REF_REV (last commit before the change) with
#                  every src/external/icon file except engine.py overlaid from
#                  the working tree, so the two sides differ only in engine.py
#          Accuracy matrices, node counts and CAST batch counts must be
#          bit-identical. Two processes agreeing also demonstrates that the
#          pipeline is deterministic under the settings in main.py.
#          The historical run HIST_REF is compared for information only: it
#          predates the determinism fix and is not reproducible (roadmap §5).
#
# Formal experiments (scripts/run_icon_8task_multiseed.sh) must not start until
# this script prints GATE PASSED.
set -euo pipefail
cd "$(dirname "$0")/.."

REF_REV="${REF_REV:-4036892}"
HIST_REF="${HIST_REF:-results/runs/icon-8task-pilot-20260905-171804}"
REF_WT="tmp/gate-ref-worktree"
DATA_ROOT="data/domainnet"
STAMP=$(date +%Y%m%d-%H%M%S)
SMOKE_DIR="results/runs/gate-group-metrics-smoke-${STAMP}"
FULL_DIR="results/runs/gate-group-metrics-full-${STAMP}"
FULL=0
[[ "${1:-}" == "--full" ]] && FULL=1

if [[ "$(which python)" != *"/envs/cil_project/"* ]]; then
    echo "ERROR: activate the cil_project conda env first (see AGENTS.md)" >&2
    exit 2
fi

echo "=== Stage 1: compile + unit check ==="
python -m compileall -q src/external/icon scripts/analyze_icon_pilot.py scripts/verify_icon_group_metrics.py
python - <<'EOF'
import sys; sys.path.insert(0, '.')
from src.external.icon.engine import Engine
e = Engine.__new__(Engine)
e.crossed_stream = True; e.crossed_group_records = {}; e.crossed_predictions = {}
class DS: pass
ds0 = DS(); ds0.records = [{'class_id': 0, 'domain': 'real', 'role': 'task_new'},
                           {'class_id': 1, 'domain': 'real', 'role': 'task_new'}]
ds3 = DS(); ds3.records = [{'class_id': 30, 'domain': 'real', 'role': 'task_new'},
                           {'class_id': 0, 'domain': 'clipart', 'role': 'return_current'},
                           {'class_id': 1, 'domain': 'clipart', 'role': 'return_current'}]
e._crossed_last_predictions = [0, 1]; e._record_crossed_group_metrics(0, 0, ds0)
e._crossed_last_predictions = [0, 5]; e._record_crossed_group_metrics(3, 0, ds0)
e._crossed_last_predictions = [30, 30, 1]; e._record_crossed_group_metrics(3, 3, ds3)
s = e._crossed_group_summary()
assert s['3']['by_group']['return_current']['accuracy'] == 50.0
assert s['3']['by_group']['return_classes_real']['accuracy'] == 50.0
assert s['3']['by_group']['new_current']['accuracy'] == 100.0
assert s['3']['by_domain']['clipart']['total'] == 2
assert s['0']['by_group']['new_current']['accuracy'] == 100.0
print('unit check OK')
EOF

run_cfg() {
    # run_cfg <out_root> <config> <gpu> <extra args...>
    local root=$1 cfg=$2 gpu=$3; shift 3
    local flags=()
    case $cfg in
        adapter_only)    ;;
        adapter_cast)    flags+=(--use_cast_loss) ;;
        adapter_ic)      flags+=(--crossed-paper-ic) ;;
        adapter_cast_ic) flags+=(--use_cast_loss --crossed-paper-ic) ;;
        *) echo "unknown config $cfg" >&2; return 2 ;;
    esac
    local out="$PWD/$root/$cfg"
    mkdir -p "$out"
    # SRC_ROOT selects which checkout provides src/external/icon (default: this one)
    (
        cd "${SRC_ROOT:-.}"
        CUDA_VISIBLE_DEVICES=$gpu python -m src.external.icon.main \
            --crossed-metadata-path "$DATA_ROOT/metadata/controlled" \
            --crossed-image-base-path "$DATA_ROOT/images" \
            --output_dir "$out" --versatile_inc "${flags[@]}" "$@" \
            > "$out/stdout.log" 2>&1
    )
}

echo
echo "=== Stage 2: tiny smoke -> $SMOKE_DIR ==="
SMOKE_ARGS=(--crossed-eval-split val --seed 1 --epochs 4 --batch-size 32 --num_tasks 4
            --crossed-max-train-per-class-domain 4 --crossed-max-eval-per-class-domain 2)
run_cfg "$SMOKE_DIR" adapter_only    0 "${SMOKE_ARGS[@]}" & P0=$!
run_cfg "$SMOKE_DIR" adapter_cast_ic 1 "${SMOKE_ARGS[@]}" & P1=$!
FAIL=0
wait $P0 || { echo "adapter_only smoke FAILED (see $SMOKE_DIR/adapter_only/stdout.log)"; FAIL=1; }
wait $P1 || { echo "adapter_cast_ic smoke FAILED (see $SMOKE_DIR/adapter_cast_ic/stdout.log)"; FAIL=1; }
[[ $FAIL -eq 0 ]] || exit 1
python scripts/verify_icon_group_metrics.py --check-internal "$SMOKE_DIR"
python scripts/analyze_icon_pilot.py "$SMOKE_DIR" > "$SMOKE_DIR/analysis.txt"
echo "analyzer ran; see $SMOKE_DIR/analysis.txt"

if [[ $FULL -eq 1 ]]; then
    echo
    echo "=== Stage 3: working tree vs $REF_REV (engine.py only) -> $FULL_DIR ==="
    git rev-parse --verify --quiet "$REF_REV^{commit}" >/dev/null || { echo "REF_REV $REF_REV not found" >&2; exit 2; }
    git worktree remove --force "$REF_WT" 2>/dev/null || rm -rf "$REF_WT"
    git worktree prune
    git worktree add --detach "$REF_WT" "$REF_REV" >/dev/null
    for f in src/external/icon/*.py; do
        [[ "$(basename "$f")" == "engine.py" ]] && continue
        cp "$f" "$REF_WT/$f"
    done
    rm -rf "$REF_WT/data" && ln -s "$PWD/data" "$REF_WT/data"
    echo "reference worktree: $REF_WT ($(git -C "$REF_WT" rev-parse --short HEAD)); files differing from working tree:"
    diff -rq src/external/icon "$REF_WT/src/external/icon" -x __pycache__ | sed 's/^/    /' || true

    FULL_ARGS=(--crossed-eval-split test --seed 20260905 --epochs 5 --batch-size 32 --num_tasks 8)
    run_cfg "$FULL_DIR/current"   adapter_cast_ic 0 "${FULL_ARGS[@]}" & P0=$!
    SRC_ROOT="$PWD/$REF_WT" run_cfg "$FULL_DIR/reference" adapter_cast_ic 1 "${FULL_ARGS[@]}" & P1=$!
    wait $P0 || { echo "current adapter_cast_ic FAILED (see $FULL_DIR/current/adapter_cast_ic/stdout.log)"; FAIL=1; }
    wait $P1 || { echo "reference adapter_cast_ic FAILED (see $FULL_DIR/reference/adapter_cast_ic/stdout.log)"; FAIL=1; }
    [[ $FAIL -eq 0 ]] || exit 1
    python scripts/verify_icon_group_metrics.py \
        --check-internal "$FULL_DIR/current" \
        --compare "$FULL_DIR/current" "$FULL_DIR/reference"
    if [[ -d "$HIST_REF" ]]; then
        echo "--- informational: vs historical $HIST_REF (pre-determinism-fix, not reproducible) ---"
        python scripts/verify_icon_group_metrics.py --compare "$FULL_DIR/current" "$HIST_REF" || true
    fi
    python scripts/analyze_icon_pilot.py "$FULL_DIR/current" | tee "$FULL_DIR/current/analysis.txt"
    git worktree remove --force "$REF_WT" && echo "reference worktree removed"
fi

echo
echo "GATE PASSED"
