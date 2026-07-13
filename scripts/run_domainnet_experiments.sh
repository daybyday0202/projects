#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON="${PYTHON:-$ROOT/.venv/bin/python}"
META="${DOMAINNET_META:-$ROOT/data/domainnet/metadata/controlled}"
IMAGES="${DOMAINNET_IMAGES:-$ROOT/data/domainnet/images}"

GPU="${GPU:-0}"
SEED="${SEED:-0}"
NEPOCHS="${NEPOCHS:-100}"
BATCH_SIZE="${BATCH_SIZE:-128}"
LR="${LR:-0.05}"

export MPLCONFIGDIR="${MPLCONFIGDIR:-$ROOT/.cache/matplotlib}"
mkdir -p "$MPLCONFIGDIR" "$ROOT/results/runs"

run_experiment() {
  local approach="$1"
  shift
  "$PYTHON" "$ROOT/src/train.py" \
    --gpu "$GPU" \
    --seed "$SEED" \
    --datasets domainnet \
    --approach "$approach" \
    --network resnet18 \
    --nepochs "$NEPOCHS" \
    --batch-size "$BATCH_SIZE" \
    --lr "$LR" \
    --num-tasks 10 \
    --domainnet-path "$META" \
    --domainnet-image-base-path "$IMAGES" \
    --output-dir "$ROOT/results/runs/${approach}-seed-${SEED}" \
    "$@"
}

run_experiment finetuning
run_experiment ewc --lamb 5000
run_experiment lwf --lamb 1
run_experiment semantic_er_ce
run_experiment semantic_proto_replay
run_experiment semantic_multi_proto_replay
run_experiment my_method
