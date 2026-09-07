#!/usr/bin/env bash
# Style-negative unmasking screening / judgment runs
# (docs/icon-style-negatives-plan-zh.md §五).
#
#   bash scripts/run_icon_style_negatives.sh                 # val, magnet + all_old, 3 seeds
#   EVAL_SPLIT=test BASELINE_ROOT=results/runs/icon-10task-test-adapteronly-20260906-105014 \
#       bash scripts/run_icon_style_negatives.sh
#   DETACH=1 bash scripts/run_icon_style_negatives.sh   # detached-old-heads variant (plan doc §七);
#                                                       # configs are named adapter_only_neg_<mode>_detach
#
# Layout: seed_<s>/adapter_only_neg_<mode>/ (analyzers discover the config names).
# If BASELINE_ROOT is given, its seed_<s>/adapter_only/ directories are copied in
# so the analyzers show the baseline in the same tables. This is valid because the
# gate (scripts/test_icon_style_negatives.sh) proves the flag-off path is
# bit-identical to the pre-change engine; do not reuse a baseline whose seeds or
# eval split differ.
# BASELINE_ROOT=none skips the copy (e.g. when a fresh baseline is trained into the same tree).
set -euo pipefail
cd "$(dirname "$0")/.."

SEEDS="${SEEDS:-20260905 20260906 20260907}"
MODES="${MODES:-magnet all_old}"
DETACH="${DETACH:-0}"
EVAL_SPLIT="${EVAL_SPLIT:-val}"
EPOCHS="${EPOCHS:-5}"
BATCH_SIZE="${BATCH_SIZE:-32}"
NUM_TASKS="${NUM_TASKS:-10}"
BASELINE_ROOT="${BASELINE_ROOT:-results/runs/icon-10task-stylemagnet-20260906-100326}"
DATA_ROOT="data/domainnet"
EXP_NAME="${EXP_NAME:-icon-10task-styleneg-$(date +%Y%m%d-%H%M%S)}"
ROOT="results/runs/$EXP_NAME"

if [[ "$(which python)" != *"/envs/cil_project/"* ]]; then
    echo "ERROR: activate the cil_project conda env first (see AGENTS.md)" >&2; exit 2
fi
if (( EPOCHS <= 3 )); then
    echo "ERROR: EPOCHS=$EPOCHS must be > num_freeze_epochs (3)" >&2; exit 2
fi
for m in $MODES; do
    [[ "$m" == magnet || "$m" == all_old ]] || { echo "unknown mode $m" >&2; exit 2; }
done

mkdir -p "$ROOT"
echo "=== ICON style-negative unmasking runs ==="
echo "experiment : $EXP_NAME"
echo "seeds      : $SEEDS   modes: $MODES   detach old heads: $DETACH"
echo "eval split : $EVAL_SPLIT   epochs: $EPOCHS   batch: $BATCH_SIZE   tasks: $NUM_TASKS"
echo "baseline   : ${BASELINE_ROOT:-<none>}"
echo

if [[ -n "$BASELINE_ROOT" && "$BASELINE_ROOT" != "none" ]]; then
    for seed in $SEEDS; do
        src="$BASELINE_ROOT/seed_$seed/adapter_only"
        [[ -f "$src/crossed_results.json" ]] || { echo "ERROR: baseline $src missing" >&2; exit 2; }
        bsplit=$(python -c "import json,sys; print(json.load(open(sys.argv[1]))['crossed_eval_split'])" "$src/config.json")
        [[ "$bsplit" == "$EVAL_SPLIT" ]] || { echo "ERROR: baseline split $bsplit != $EVAL_SPLIT" >&2; exit 2; }
        mkdir -p "$ROOT/seed_$seed"
        cp -r "$src" "$ROOT/seed_$seed/adapter_only"
    done
    echo "baseline adapter_only copied from $BASELINE_ROOT" | tee "$ROOT/baseline_source.txt"
fi

run_one() {
    local seed=$1 mode=$2 gpu=$3 out="$ROOT/seed_$1/adapter_only_neg_$2"
    local extra=()
    if (( DETACH )); then out="${out}_detach"; extra+=(--crossed-style-negatives-detach-old-heads); fi
    mkdir -p "$out"
    echo "[$(date +%H:%M:%S)] start  seed=$seed mode=$mode gpu=$gpu"
    if ! CUDA_VISIBLE_DEVICES=$gpu python -m src.external.icon.main \
        --crossed-metadata-path "$DATA_ROOT/metadata/controlled" \
        --crossed-image-base-path "$DATA_ROOT/images" \
        --crossed-eval-split "$EVAL_SPLIT" \
        --seed "$seed" --epochs "$EPOCHS" --batch-size "$BATCH_SIZE" --num_tasks "$NUM_TASKS" \
        --output_dir "$out" --versatile_inc --crossed-style-negatives "$mode" "${extra[@]}" \
        > "$out/stdout.log" 2>&1; then
        echo "[$(date +%H:%M:%S)] FAILED seed=$seed mode=$mode -> $out/stdout.log"; return 1
    fi
    local frozen unfrozen active
    frozen=$(grep -c "Freezing adapter" "$out/stdout.log" || true)
    unfrozen=$(grep -c "Unfreezing adapter" "$out/stdout.log" || true)
    active=$(grep -c "Style negatives (.*) active" "$out/stdout.log" || true)
    if [[ "$frozen" != "$unfrozen" || "$unfrozen" != "$((NUM_TASKS-1))" ]]; then
        echo "[$(date +%H:%M:%S)] FAILED seed=$seed mode=$mode: Freezing=$frozen Unfreezing=$unfrozen (expected $((NUM_TASKS-1)))"; return 1
    fi
    if (( active == 0 )); then
        echo "[$(date +%H:%M:%S)] FAILED seed=$seed mode=$mode: style negatives never active"; return 1
    fi
    echo "[$(date +%H:%M:%S)] done   seed=$seed mode=$mode (freeze/unfreeze $frozen/$unfrozen, active tasks $active)"
}

# grid of (seed, mode), two jobs at a time on the two GPUs
JOBS=()
for seed in $SEEDS; do for mode in $MODES; do JOBS+=("$seed $mode"); done; done
i=0
while (( i < ${#JOBS[@]} )); do
    run_one ${JOBS[i]} 0 & P0=$!
    P1=""
    if (( i + 1 < ${#JOBS[@]} )); then run_one ${JOBS[i+1]} 1 & P1=$!; fi
    FAIL=0
    wait $P0 || FAIL=1
    if [[ -n "$P1" ]]; then wait $P1 || FAIL=1; fi
    if (( FAIL )); then echo "aborting: a run failed" >&2; exit 1; fi
    i=$(( i + 2 ))
done

echo; echo "=== all runs finished: $ROOT ==="
python scripts/analyze_icon_pilot.py "$ROOT" --json "$ROOT/summary.json" | tee "$ROOT/analysis.txt"
python scripts/analyze_icon_confusion.py "$ROOT" | tee "$ROOT/confusion.txt"
