#!/usr/bin/env bash
# Confirmation run for the "style magnet" hypothesis (roadmap §6.6 step 2).
#
# adapter_only only, all 10 tasks, so that task 9 returns classes 10-14 in
# clipart while classes 0-4 were already trained in clipart at task 3.
# Pre-registered prediction: among task-9 return_current errors, the share
# predicted as an old clipart-trained class (0-4) is >= 3x chance (5/89).
#
#   bash scripts/run_icon_style_magnet.sh
#   SEEDS="1 2 3" bash scripts/run_icon_style_magnet.sh
#
# Layout matches run_icon_8task_multiseed.sh (seed_<s>/<config>/) so both
# analyzers work on the output root.
set -euo pipefail
cd "$(dirname "$0")/.."

SEEDS="${SEEDS:-20260905 20260906 20260907}"
EVAL_SPLIT="${EVAL_SPLIT:-val}"
EPOCHS="${EPOCHS:-5}"
BATCH_SIZE="${BATCH_SIZE:-32}"
NUM_TASKS="${NUM_TASKS:-10}"
CONFIG="${CONFIG:-adapter_only}"
DATA_ROOT="data/domainnet"
EXP_NAME="${EXP_NAME:-icon-10task-stylemagnet-$(date +%Y%m%d-%H%M%S)}"
ROOT="results/runs/$EXP_NAME"

if [[ "$(which python)" != *"/envs/cil_project/"* ]]; then
    echo "ERROR: activate the cil_project conda env first (see AGENTS.md)" >&2; exit 2
fi
if (( EPOCHS <= 3 )); then
    echo "ERROR: EPOCHS=$EPOCHS must be > num_freeze_epochs (3)" >&2; exit 2
fi
flags=()
case $CONFIG in
    adapter_only)    ;;
    adapter_cast)    flags+=(--use_cast_loss) ;;
    adapter_ic)      flags+=(--crossed-paper-ic) ;;
    adapter_cast_ic) flags+=(--use_cast_loss --crossed-paper-ic) ;;
    *) echo "unknown CONFIG=$CONFIG" >&2; exit 2 ;;
esac

mkdir -p "$ROOT"
echo "=== ICON style-magnet confirmation ==="
echo "experiment : $EXP_NAME"
echo "seeds      : $SEEDS   config: $CONFIG"
echo "eval split : $EVAL_SPLIT   epochs: $EPOCHS   batch: $BATCH_SIZE   tasks: $NUM_TASKS"
echo

run_seed() {
    local seed=$1 gpu=$2 out="$ROOT/seed_$1/$CONFIG"
    mkdir -p "$out"
    echo "[$(date +%H:%M:%S)] start  seed=$seed gpu=$gpu"
    if ! CUDA_VISIBLE_DEVICES=$gpu python -m src.external.icon.main \
        --crossed-metadata-path "$DATA_ROOT/metadata/controlled" \
        --crossed-image-base-path "$DATA_ROOT/images" \
        --crossed-eval-split "$EVAL_SPLIT" \
        --seed "$seed" --epochs "$EPOCHS" --batch-size "$BATCH_SIZE" --num_tasks "$NUM_TASKS" \
        --output_dir "$out" --versatile_inc "${flags[@]}" \
        > "$out/stdout.log" 2>&1; then
        echo "[$(date +%H:%M:%S)] FAILED seed=$seed -> $out/stdout.log"; return 1
    fi
    local frozen unfrozen
    frozen=$(grep -c "Freezing adapter" "$out/stdout.log" || true)
    unfrozen=$(grep -c "Unfreezing adapter" "$out/stdout.log" || true)
    if [[ "$frozen" != "$unfrozen" || "$unfrozen" != "$((NUM_TASKS-1))" ]]; then
        echo "[$(date +%H:%M:%S)] FAILED seed=$seed: Freezing=$frozen Unfreezing=$unfrozen (expected $((NUM_TASKS-1)))"; return 1
    fi
    echo "[$(date +%H:%M:%S)] done   seed=$seed (freeze/unfreeze $frozen/$unfrozen)"
}

# two seeds at a time on the two GPUs
set -- $SEEDS
while (( $# )); do
    run_seed "$1" 0 & P0=$!
    P1=""
    if (( $# >= 2 )); then run_seed "$2" 1 & P1=$!; fi
    FAIL=0
    wait $P0 || FAIL=1
    if [[ -n "$P1" ]]; then wait $P1 || FAIL=1; fi
    if (( FAIL )); then echo "aborting: a seed failed" >&2; exit 1; fi
    shift $(( $# >= 2 ? 2 : 1 ))
done

echo; echo "=== all runs finished: $ROOT ==="
python scripts/analyze_icon_pilot.py "$ROOT" --json "$ROOT/summary.json" | tee "$ROOT/analysis.txt"
python scripts/analyze_icon_confusion.py "$ROOT" | tee "$ROOT/confusion.txt"
