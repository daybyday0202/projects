#!/usr/bin/env bash
#
# experiment-calibration SessionStart hook
#
# Renders a compact status report if the current project has .experiment-calibration/state.json.

set -uo pipefail

PROJECT_DIR="${CLAUDE_PROJECT_DIR:-.}"
STATE_FILE="$PROJECT_DIR/.experiment-calibration/state.json"

if [[ ! -f "$STATE_FILE" ]]; then
  exit 0
fi

if ! command -v jq >/dev/null 2>&1; then
  cat <<'EOF'
[experiment-calibration] SessionStart: jq not installed; skipping auto status report.
Say "experiment status" for a full dashboard.
EOF
  exit 0
fi

state=$(cat "$STATE_FILE")
schema_version=$(echo "$state" | jq -r '.schema_version // "unknown"')
rubric_version=$(echo "$state" | jq -r '.rubric_version // "v0"')
calibration_samples=$(echo "$state" | jq -r '.calibration_samples // 0')
hooks_installed=$(echo "$state" | jq -r '.hooks_installed // false')
active_predictions=$(echo "$state" | jq -r '.active_predictions // [] | length')
active_experiments=$(echo "$state" | jq -r '.active_experiments // [] | length')
pending_retros=$(echo "$state" | jq -r '.pending_retros // [] | length')
replay_debt=$(echo "$state" | jq -r '.rubric_replay_debt // [] | length')
last_prediction_at=$(echo "$state" | jq -r '.last_prediction_at // ""')
last_metric_grounding_at=$(echo "$state" | jq -r '.last_metric_grounding_at // ""')
last_retro_at=$(echo "$state" | jq -r '.last_retro_at // ""')
last_bump_at=$(echo "$state" | jq -r '.last_bump_at // ""')
last_change_log_at=$(echo "$state" | jq -r '.last_change_log_at // ""')
last_structure_snapshot_at=$(echo "$state" | jq -r '.last_structure_snapshot_at // ""')

LATEST_SCHEMA="1.0"
schema_warning=""
if [[ "$schema_version" != "$LATEST_SCHEMA" && "$schema_version" != "unknown" ]]; then
  schema_warning="schema mismatch: state=${schema_version}, expected=${LATEST_SCHEMA}."
elif [[ "$schema_version" == "unknown" ]]; then
  schema_warning="state.schema_version missing or unreadable."
fi

echo ""
echo "[experiment-calibration / SessionStart]"
echo ""
echo "Rubric: ${rubric_version} | Calibration samples: ${calibration_samples}"
echo "Active predictions: ${active_predictions} | Active experiments: ${active_experiments} | Pending retros: ${pending_retros}"
echo "Rubric replay debt: ${replay_debt} | Hooks installed: ${hooks_installed}"
[[ -n "$last_prediction_at" ]] && echo "Last prediction: ${last_prediction_at}"
[[ -n "$last_metric_grounding_at" ]] && echo "Last metric grounding: ${last_metric_grounding_at}"
[[ -n "$last_retro_at" ]] && echo "Last retro: ${last_retro_at}"
[[ -n "$last_bump_at" ]] && echo "Last bump: ${last_bump_at}"
[[ -n "$last_change_log_at" ]] && echo "Last change log: ${last_change_log_at}"
[[ -n "$last_structure_snapshot_at" ]] && echo "Last structure snapshot: ${last_structure_snapshot_at}"
[[ -n "$schema_warning" ]] && echo "Warning: ${schema_warning}"
if [[ "$hooks_installed" != "true" ]]; then
  echo "Warning: immutability hook is not installed; prediction protection is manual."
fi
if [[ "$replay_debt" -gt 0 ]]; then
  echo "Warning: rubric replay debt exists; run experiment-bump/status before promoting more changes."
fi

echo ""
echo "Do not start actions automatically. Wait for the user. Say \"experiment status\" for details."
echo ""

exit 0
