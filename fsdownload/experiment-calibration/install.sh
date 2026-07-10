#!/usr/bin/env bash
#
# experiment-calibration / install.sh
#
# Installs the experiment-calibration skills into Claude Code and/or Codex skill directories.
# By default it symlinks sub-skills for Claude Code. Codex installs the root package plus sub-skills.
#
# Usage:
#   bash install.sh                    # Claude Code install, symlink mode
#   bash install.sh --copy             # Claude Code install, copy mode
#   bash install.sh --codex            # Codex install
#   bash install.sh --all              # Claude Code and Codex
#   bash install.sh --reinstall-hooks <project-dir>
#                                      # refresh hook scripts in an initialized research project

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

SCRIPT_DIR="$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"

MODE="symlink"
TARGET_AGENT="claude"

if [[ "${1:-}" == "--reinstall-hooks" ]]; then
  PROJECT_DIR="${2:-}"
  if [[ -z "$PROJECT_DIR" ]]; then
    echo "Usage: bash install.sh --reinstall-hooks <path-to-research-project>"
    echo "The project must already have been initialized via /experiment-init."
    exit 1
  fi
  if [[ ! -d "$PROJECT_DIR" ]]; then
    echo "Project dir not found: $PROJECT_DIR"
    exit 1
  fi
  if [[ ! -f "$PROJECT_DIR/.experiment-calibration/state.json" ]]; then
    echo "$PROJECT_DIR is not an experiment-calibration project (no .experiment-calibration/state.json)."
    echo "Run /experiment-init in that directory first."
    exit 1
  fi

  HOOK_DST="$PROJECT_DIR/.experiment-calibration/hooks"
  mkdir -p "$HOOK_DST"

  echo ""
  echo "Reinstalling hook scripts in: $PROJECT_DIR"
  echo "  source: $SCRIPT_DIR/hooks/"
  echo ""

  for hook_script in prediction-immutability.sh session-start.sh log-event.sh; do
    if [[ -f "$SCRIPT_DIR/hooks/$hook_script" ]]; then
      cp "$SCRIPT_DIR/hooks/$hook_script" "$HOOK_DST/$hook_script"
      chmod +x "$HOOK_DST/$hook_script"
      echo "  updated: .experiment-calibration/hooks/$hook_script"
    else
      echo "  missing in source: hooks/$hook_script (skipped)"
    fi
  done

  echo ""
  echo "Hook scripts reinstalled."
  echo "This did not touch .experiment-calibration/state.json, .claude/settings.json, predictions, experiments, reports, or rubric files."
  echo ""
  exit 0
fi

for arg in "$@"; do
  case "$arg" in
    --copy)
      MODE="copy"
      ;;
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
      sed -n '1,35p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown argument: $arg"
      echo "Usage: bash install.sh [--copy] [--claude|--codex|--all]"
      exit 1
      ;;
  esac
done

if [[ ! -f "$SCRIPT_DIR/SKILL.md" ]]; then
  echo "Missing: $SCRIPT_DIR/SKILL.md"
  echo "Are you running install.sh from the experiment-calibration root?"
  exit 1
fi

for s in "${SUB_SKILLS[@]}"; do
  if [[ ! -f "$SCRIPT_DIR/skills/$s/SKILL.md" ]]; then
    echo "Missing: $SCRIPT_DIR/skills/$s/SKILL.md"
    echo "Are you running install.sh from the experiment-calibration root?"
    exit 1
  fi
done

skill_source() {
  local skill="$1"
  if [[ "$skill" == "experiment-calibration" ]]; then
    echo "$SCRIPT_DIR"
  else
    echo "$SCRIPT_DIR/skills/$skill"
  fi
}

detect_conflicts() {
  local target_dir="$1"
  shift
  local warned=0

  for s in "$@"; do
    local src
    src=$(skill_source "$s")
    local target="$target_dir/$s"
    if [[ -e "$target" || -L "$target" ]]; then
      if [[ -L "$target" ]]; then
        local existing
        existing=$(readlink "$target")
        if [[ "$existing" != "$src" ]]; then
          echo "Warning: $target already symlinked to: $existing"
          warned=1
        fi
      else
        echo "Warning: $target exists and will be overwritten"
        warned=1
      fi
    fi
  done

  return "$warned"
}

install_skills() {
  local label="$1"
  local target_dir="$2"
  shift 2

  mkdir -p "$target_dir"

  echo ""
  echo "Installing experiment-calibration for $label (mode: $MODE)"
  echo "  source: $SCRIPT_DIR"
  echo "  target: $target_dir/"
  echo ""

  for s in "$@"; do
    local src
    src=$(skill_source "$s")
    local dst="$target_dir/$s"

    if [[ -e "$dst" || -L "$dst" ]]; then
      rm -rf "$dst"
    fi

    if [[ "$MODE" == "symlink" ]]; then
      ln -s "$src" "$dst"
      echo "  symlinked: $s"
    else
      cp -R "$src" "$dst"
      if [[ "$s" == "experiment-calibration" ]]; then
        rm -rf "$dst/.git"
      fi
      echo "  copied:    $s"
    fi
  done
}

WARNED=0
if [[ "$TARGET_AGENT" == "claude" || "$TARGET_AGENT" == "all" ]]; then
  detect_conflicts "$HOME/.claude/skills" "${CLAUDE_SKILLS[@]}" || WARNED=1
fi
if [[ "$TARGET_AGENT" == "codex" || "$TARGET_AGENT" == "all" ]]; then
  detect_conflicts "$HOME/.codex/skills" "${CODEX_SKILLS[@]}" || WARNED=1
fi

if [[ $WARNED -eq 1 ]]; then
  echo ""
  read -p "Continue and overwrite? (y/N) " -n 1 -r
  echo ""
  if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    echo "Aborted."
    exit 1
  fi
fi

if [[ "$TARGET_AGENT" == "claude" || "$TARGET_AGENT" == "all" ]]; then
  install_skills "Claude Code" "$HOME/.claude/skills" "${CLAUDE_SKILLS[@]}"
fi

if [[ "$TARGET_AGENT" == "codex" || "$TARGET_AGENT" == "all" ]]; then
  install_skills "Codex" "$HOME/.codex/skills" "${CODEX_SKILLS[@]}"
fi

echo ""
echo "Install complete."
echo ""
echo "Next steps:"
echo "  1. cd into a research project directory"
echo "  2. Open Claude Code or Codex there"
echo "  3. Say: experiment init"
echo ""
if [[ "$MODE" == "symlink" ]]; then
  echo "Mode: symlink. Edits to this package take effect immediately."
else
  echo "Mode: copy. Re-run install.sh to update installed skills."
fi
echo ""
