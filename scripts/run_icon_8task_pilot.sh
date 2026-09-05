#!/bin/bash
# ICON 8-task Pilot Experiment
# Comparing Adapter / +CAST / +IC / +CAST+IC on mixed task scenario

# Run from project root
cd "$(dirname "$0")/.."

SEED=20260905
DATA_ROOT="data/domainnet"
EPOCHS=3  # Adjust based on your typical setup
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

    local use_cast="False"
    local use_ic="False"

    case $config in
        "adapter_only")
            use_cast="False"
            use_ic="False"
            ;;
        "adapter_cast")
            use_cast="True"
            use_ic="False"
            ;;
        "adapter_ic")
            use_cast="False"
            use_ic="True"
            ;;
        "adapter_cast_ic")
            use_cast="True"
            use_ic="True"
            ;;
    esac

    local run_name="${EXP_NAME}/${config}"

    echo "Starting: $run_name on GPU $gpu"
    echo "  CAST: $use_cast, IC: $use_ic"

    CUDA_VISIBLE_DEVICES=$gpu python -m src.external.icon.crossed_domainnet \
        --data_root $DATA_ROOT \
        --seed $SEED \
        --epochs $EPOCHS \
        --batch_size $BATCH_SIZE \
        --use_cast_loss $use_cast \
        --use_incremental_classifier $use_ic \
        --num_tasks 8 \
        --exp_name $run_name \
        --no_checkpoint \
        > "results/runs/$run_name/stdout.log" 2>&1

    echo "Completed: $run_name"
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
