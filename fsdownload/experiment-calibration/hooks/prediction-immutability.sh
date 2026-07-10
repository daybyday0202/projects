#!/usr/bin/env bash
#
# experiment-calibration prediction immutability hook
#
# Blocks edits to prediction sections in .experiment-calibration/predictions/*.md.
# Allows appending retrospective content below retrospective headings.

set -uo pipefail

if [[ "${EXPERIMENT_BYPASS_IMMUTABILITY:-0}" == "1" ]]; then
  echo "[experiment-calibration] IMMUTABILITY BYPASS active (EXPERIMENT_BYPASS_IMMUTABILITY=1)." >&2
  echo "[experiment-calibration] Use only for formatting fixes; the bypass is visible in local history." >&2
  exit 0
fi

input=$(cat)
if [[ -z "$input" ]]; then
  exit 0
fi

tool_name=$(printf '%s' "$input" | jq -r '.tool_name // empty' 2>/dev/null || echo "")
file_path=$(printf '%s' "$input" | jq -r '.tool_input.file_path // empty' 2>/dev/null || echo "")

if [[ "$tool_name" != "Edit" && "$tool_name" != "Write" ]]; then
  exit 0
fi

if [[ -z "$file_path" ]]; then
  exit 0
fi

case "$file_path" in
  */.experiment-calibration/predictions/*.md|.experiment-calibration/predictions/*.md)
    ;;
  *)
    exit 0
    ;;
esac

if [[ "$tool_name" == "Write" && ! -f "$file_path" ]]; then
  exit 0
fi

if [[ "$tool_name" == "Edit" ]]; then
  old_string=$(printf '%s' "$input" | jq -r '.tool_input.old_string // empty' 2>/dev/null || echo "")
  if [[ -z "$old_string" ]]; then
    exit 0
  fi

  prediction_section=$(awk '
    /^## / {
      if ($0 ~ /^## (预测|Prediction|Experiment Prediction)([^a-zA-Z]|$)/) {
        in_pred=1; print; next
      } else if (in_pred) {
        exit
      }
    }
    in_pred { print }
  ' "$file_path" 2>/dev/null || echo "")

  if [[ -z "$prediction_section" ]]; then
    exit 0
  fi

  pred_tmp=$(mktemp)
  printf '%s' "$prediction_section" > "$pred_tmp"

  if grep -qF -- "$old_string" "$pred_tmp" 2>/dev/null; then
    rm -f "$pred_tmp"
    cat >&2 <<EOF

[experiment-calibration] BLOCKED: edit targets the immutable prediction section of:
  $file_path

Predictions must stay fixed after they are written. Append results under the
Retrospective section instead.

What to do instead:
  - If this is a new prediction, create a new file ending in _redo.md.
  - If results changed your interpretation, document that in the retrospective.
  - For formatting-only fixes, set EXPERIMENT_BYPASS_IMMUTABILITY=1 once.

See: experiment-calibration/shared-references/prediction-immutability.md
EOF
    exit 1
  fi

  rm -f "$pred_tmp"
  exit 0
fi

if [[ "$tool_name" == "Write" && -f "$file_path" ]]; then
  cat >&2 <<EOF

[experiment-calibration] BLOCKED: Write would overwrite an existing prediction file:
  $file_path

Use Edit to append below the Retrospective section, or create a new _redo.md file.
The original prediction must be preserved.

See: experiment-calibration/shared-references/prediction-immutability.md
EOF
  exit 1
fi

exit 0
