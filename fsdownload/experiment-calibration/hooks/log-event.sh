#!/usr/bin/env bash
#
# experiment-calibration passive metadata logger
#
# Does not store raw prompt text.

set -uo pipefail

PROJECT_DIR="${CLAUDE_PROJECT_DIR:-.}"
STATE_FILE="$PROJECT_DIR/.experiment-calibration/state.json"

if [[ ! -f "$STATE_FILE" ]]; then
  exit 0
fi

EVENT_TYPE="${1:-event}"
CACHE_DIR="$PROJECT_DIR/.experiment-calibration/cache"
LOG_FILE="$CACHE_DIR/usage.jsonl"

mkdir -p "$CACHE_DIR"

timestamp=$(date +%Y-%m-%dT%H:%M:%S%z)

printf '{"timestamp":"%s","event":"%s","project":"%s"}\n' \
  "$timestamp" \
  "$EVENT_TYPE" \
  "$(basename "$PROJECT_DIR")" >> "$LOG_FILE"

exit 0
