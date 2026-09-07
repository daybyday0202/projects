#!/usr/bin/env bash
# ICON 8-task multi-seed comparison on the development split.
#
#   bash scripts/run_icon_8task_multiseed.sh                # seeds below, val split
#   SEEDS="1 2 3" EVAL_SPLIT=test bash scripts/run_icon_8task_multiseed.sh
#
# Differences from run_icon_8task_pilot.sh:
#   * several seeds, laid out as results/runs/<exp>/seed_<s>/<config>/
#   * development split is `val` by default (test is reserved for final numbers)
#   * failures propagate: a crashed config aborts the script with its log path
#   * each finished log is checked for adapter unfreezing (CAST sanity)
#   * the analyzer is run at the end
#
# Do NOT run before scripts/test_icon_group_metrics.sh prints GATE PASSED.
set -euo pipefail
cd "$(dirname "$0")/.."

SEEDS="${SEEDS:-20260905 20260906 20260907}"
EVAL_SPLIT="${EVAL_SPLIT:-val}"
EPOCHS="${EPOCHS:-5}"          # must exceed --num_freeze_epochs (3)
BATCH_SIZE="${BATCH_SIZE:-32}"
NUM_TASKS="${NUM_TASKS:-8}"
DATA_ROOT="data/domainnet"
CONFIGS=(adapter_only adapter_cast adapter_ic adapter_cast_ic)
EXP_NAME="${EXP_NAME:-icon-8task-multiseed-$(date +%Y%m%d-%H%M%S)}"
ROOT="results/runs/$EXP_NAME"

if [[ "$(which python)" != *"/envs/cil_project/"* ]]; then
    echo "ERROR: activate the cil_project conda env first (see AGENTS.md)" >&2
    exit 2
fi
if (( EPOCHS <= 3 )); then
    echo "ERROR: EPOCHS=$EPOCHS must be > num_freeze_epochs (3), otherwise adapters never unfreeze" >&2
    exit 2
fi

mkdir -p "$ROOT"
echo "=== ICON 8-task multi-seed ==="
echo "experiment : $EXP_NAME"
echo "seeds      : $SEEDS"
echo "eval split : $EVAL_SPLIT   epochs: $EPOCHS   batch: $BATCH_SIZE   tasks: $NUM_TASKS"
echo

run_cfg() {
    local seed=$1 cfg=$2 gpu=$3
    local flags=()
    case $cfg in
        adapter_only)    ;;
        adapter_cast)    flags+=(--use_cast_loss) ;;
        adapter_ic)      flags+=(--crossed-paper-ic) ;;
        adapter_cast_ic) flags+=(--use_cast_loss --crossed-paper-ic) ;;
    esac
    local out="$ROOT/seed_${seed}/$cfg"
    mkdir -p "$out"
    echo "[$(date +%H:%M:%S)] start  seed=$seed $cfg gpu=$gpu"
    if ! CUDA_VISIBLE_DEVICES=$gpu python -m src.external.icon.main \
        --crossed-metadata-path "$DATA_ROOT/metadata/controlled" \
        --crossed-image-base-path "$DATA_ROOT/images" \
        --crossed-eval-split "$EVAL_SPLIT" \
        --seed "$seed" --epochs "$EPOCHS" --batch-size "$BATCH_SIZE" --num_tasks "$NUM_TASKS" \
        --output_dir "$out" --versatile_inc "${flags[@]}" \
        > "$out/stdout.log" 2>&1; then
        echo "[$(date +%H:%M:%S)] FAILED seed=$seed $cfg -> $out/stdout.log"
        return 1
    fi
    local frozen unfrozen
    frozen=$(grep -c "Freezing adapter" "$out/stdout.log" || true)
    unfrozen=$(grep -c "Unfreezing adapter" "$out/stdout.log" || true)
    if [[ "$frozen" != "$unfrozen" ]]; then
        echo "[$(date +%H:%M:%S)] FAILED seed=$seed $cfg: Freezing=$frozen Unfreezing=$unfrozen (adapters stayed frozen)"
        return 1
    fi
    echo "[$(date +%H:%M:%S)] done   seed=$seed $cfg (freeze/unfreeze $frozen/$unfrozen)"
}

for seed in $SEEDS; do
    for pair in "adapter_only adapter_cast" "adapter_ic adapter_cast_ic"; do
        set -- $pair
        run_cfg "$seed" "$1" 0 & P0=$!
        run_cfg "$seed" "$2" 1 & P1=$!
        FAIL=0
        wait $P0 || FAIL=1
        wait $P1 || FAIL=1
        if (( FAIL )); then
            echo "aborting: a configuration failed (see messages above)" >&2
            exit 1
        fi
    done
done

echo
echo "=== all runs finished: $ROOT ==="
python scripts/analyze_icon_pilot.py "$ROOT" --json "$ROOT/summary.json" | tee "$ROOT/analysis.txt"
