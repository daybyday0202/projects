#!/bin/bash
# ICON 8-task Pilot Experiment
# Comparing Adapter / +CAST / +IC / +CAST+IC on mixed task scenario

# Run from project root
cd "$(dirname "$0")/.."

SEED=20260905
DATA_ROOT="data/domainnet"
# Must exceed --num_freeze_epochs (default 3), otherwise the unfreeze at
# `epoch == num_freeze_epochs` never fires and adapters stay frozen for every
# task after the first -- which silently makes CAST a no-op.
EPOCHS=5
BATCH_SIZE=32

# Four configurations
CONFIGS=(
    "adapter_only"
    "adapter_cast"
    "adapter_ic"
    "adapter_cast_ic"
)

# Experiment timestamp
TIMESTAMP=$(date +%Y%m%d-%H%M%S)
EXP_NAME="icon-8task-pilot-${TIMESTAMP}"

echo "=== ICON 8-Task Pilot Experiment ==="
echo "Experiment: $EXP_NAME"
echo "Configs: ${CONFIGS[@]}"
echo "Seed: $SEED"
echo ""

# Function to run single config
run_config() {
    local config=$1
    local gpu=$2

    local cast_flag=""
    local ic_flag=""

    case $config in
        "adapter_only")
            cast_flag=""
            ic_flag=""
            ;;
        "adapter_cast")
            cast_flag="--use_cast_loss"
            ic_flag=""
            ;;
        "adapter_ic")
            cast_flag=""
            ic_flag="--crossed-paper-ic"
            ;;
        "adapter_cast_ic")
            cast_flag="--use_cast_loss"
            ic_flag="--crossed-paper-ic"
            ;;
    esac

    local output_dir="results/runs/${EXP_NAME}/${config}"
    mkdir -p "$output_dir"

    echo "Starting: $config on GPU $gpu"
    echo "  CAST: $([ -n "$cast_flag" ] && echo 'enabled' || echo 'disabled')"
    echo "  IC: $([ -n "$ic_flag" ] && echo 'enabled' || echo 'disabled')"

    CUDA_VISIBLE_DEVICES=$gpu python -m src.external.icon.main \
        --crossed-metadata-path "$DATA_ROOT/metadata/controlled" \
        --crossed-image-base-path "$DATA_ROOT/images" \
        --crossed-eval-split test \
        --seed $SEED \
        --epochs $EPOCHS \
        --batch-size $BATCH_SIZE \
        --num_tasks 8 \
        --output_dir "$output_dir" \
        --versatile_inc \
        $cast_flag \
        $ic_flag \
        > "$output_dir/stdout.log" 2>&1

    echo "Completed: $config"
}

# Execute in parallel on 2 GPUs
# Round 1: adapter_only (GPU0) + adapter_cast (GPU1)
echo "=== Round 1 ==="
run_config "adapter_only" 0 &
PID0=$!
run_config "adapter_cast" 1 &
PID1=$!
wait $PID0 $PID1

# Round 2: adapter_ic (GPU0) + adapter_cast_ic (GPU1)
echo "=== Round 2 ==="
run_config "adapter_ic" 0 &
PID0=$!
run_config "adapter_cast_ic" 1 &
PID1=$!
wait $PID0 $PID1

echo ""
echo "=== All experiments completed ==="
echo "Results: results/runs/$EXP_NAME"
echo ""
echo "Next: Analyze with scripts/analyze_icon_pilot.py"
