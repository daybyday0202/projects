#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON="${PYTHON:-$ROOT/.venv/bin/python}"

export MPLCONFIGDIR="${MPLCONFIGDIR:-$ROOT/.cache/matplotlib}"
export PYTHONPYCACHEPREFIX="${PYTHONPYCACHEPREFIX:-/tmp/domainnet-cil-pycache}"
export LOKY_MAX_CPU_COUNT="${LOKY_MAX_CPU_COUNT:-4}"

mkdir -p "$MPLCONFIGDIR"

"$PYTHON" "$ROOT/scripts/prepare_domainnet_controlled.py" \
  --manifests "$ROOT/data/domainnet/manifests" \
  --images "$ROOT/data/domainnet/images" \
  --output "$ROOT/data/domainnet/metadata/smoke" \
  --train-per-class 2 \
  --real-val-per-class 1 \
  --real-test-per-class 1 \
  --style-val-per-class 1 \
  --style-test-per-class 1 \
  --seed 0 \
  --overwrite

"$PYTHON" "$ROOT/src/train.py" \
  --datasets domainnet \
  --num-tasks 4 \
  --network resnet18 \
  --seed 0 \
  --nepochs 1 \
  --batch-size 32 \
  --num-workers 0 \
  --approach my_method \
  --lr 0.001 \
  --domainnet-path "$ROOT/data/domainnet/metadata/smoke" \
  --domainnet-image-base-path "$ROOT/data/domainnet/images" \
  --output-dir "$ROOT/results/runs/smoke-my-method" \
  --k-max 1 \
  --tau-delete 1 \
  --lamb-distill 0.1 \
  --style-etf-log \
  --time-profile
