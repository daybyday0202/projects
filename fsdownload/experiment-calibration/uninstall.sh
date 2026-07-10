#!/usr/bin/env bash
#
# experiment-calibration / uninstall.sh
#
# Removes experiment-calibration skills from Claude Code and/or Codex skill directories.
# Does not touch initialized research projects.
#
# Usage:
#   bash uninstall.sh          # remove Claude Code install
#   bash uninstall.sh --codex  # remove Codex install
#   bash uninstall.sh --all    # remove both

set -euo pipefail

SUB_SKILLS=(
  experiment-init
  experiment-seed
  experiment-score
  experiment-score-blind
  experiment-predict
  experiment-run
  experiment-retro
  experiment-bump
  experiment-status
)

CLAUDE_SKILLS=("${SUB_SKILLS[@]}")
CODEX_SKILLS=(experiment-calibration "${SUB_SKILLS[@]}")

TARGET_AGENT="claude"
for arg in "$@"; do
  case "$arg" in
    --claude)
      TARGET_AGENT="claude"
      ;;
    --codex)
      TARGET_AGENT="codex"
      ;;
    --all)
      TARGET_AGENT="all"
      ;;
    --help|-h)
      sed -n '1,25p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown argument: $arg"
      echo "Usage: bash uninstall.sh [--claude|--codex|--all]"
      exit 1
      ;;
  esac
done

REMOVED=0

remove_skills() {
  local label="$1"
  local target_dir="$2"
  shift 2

  echo ""
  echo "Removing experiment-calibration from $label:"
  echo "  target: $target_dir/"
  echo ""

  for s in "$@"; do
    local target="$target_dir/$s"
    if [[ -L "$target" ]]; then
      rm "$target"
      echo "  removed symlink:   $s"
      REMOVED=$((REMOVED + 1))
    elif [[ -d "$target" ]]; then
      rm -rf "$target"
      echo "  removed directory: $s"
      REMOVED=$((REMOVED + 1))
    else
      echo "  not found:         $s (skipped)"
    fi
  done
}

if [[ "$TARGET_AGENT" == "claude" || "$TARGET_AGENT" == "all" ]]; then
  remove_skills "Claude Code" "$HOME/.claude/skills" "${CLAUDE_SKILLS[@]}"
fi

if [[ "$TARGET_AGENT" == "codex" || "$TARGET_AGENT" == "all" ]]; then
  remove_skills "Codex" "$HOME/.codex/skills" "${CODEX_SKILLS[@]}"
fi

echo ""
if [[ $REMOVED -gt 0 ]]; then
  echo "Uninstalled $REMOVED skill(s)."
else
  echo "Nothing to uninstall."
fi

echo ""
echo "Note: initialized research projects are not touched."
echo "Files under .experiment-calibration/ remain in each initialized research project, including state.json, experiment_rubric.md, predictions, experiments, reports, hooks, and cache."
echo ""
echo "To reinstall: bash install.sh [--codex|--all]"
echo ""
