# Experiment Calibration

A portable Claude Code/Codex skill package for research experiment calibration.

The goal is to make research judgment auditable and improvable:

```text
idea -> hypothesis -> blind score -> metric grounding -> prediction -> experiment -> result -> retrospective -> rubric bump -> replay history
```

This is intentionally experiment-first. Paper writing, submission prediction, reviewer feedback, and publication scoring are not part of the MVP.

## Default usage: drag into a project

Copy this folder into a research project root:

```text
my-research-project/
  experiment-calibration/
    SKILL.md
    skills/
    templates/
    hooks/
```

Then open Claude Code in `my-research-project/` and say:

```text
请读取 experiment-calibration/SKILL.md，并按照 experiment-init 初始化当前项目。不要安装到全局 skills。
```

or:

```text
Use ./experiment-calibration/SKILL.md and initialize this project with experiment-init. Do not install global skills.
```

During initialization, `experiment-init` should create or merge a marked Experiment Calibration block into the project-root `CLAUDE.md`. That root `CLAUDE.md` is the auto-entrypoint for future Claude Code sessions.

After initialization, future sessions normally only need natural requests such as:

```text
实验状态
实验前预测 .experiment-calibration/hypotheses/<file>.md
记录实验 .experiment-calibration/predictions/<file>.md
实验复盘 .experiment-calibration/predictions/<file>.md
升级实验 rubric
```

Claude Code will automatically read the project-root `CLAUDE.md`, then route experiment-related tasks to the local `./experiment-calibration/` package as needed.

## What initialization creates

The init skill creates or updates:

```text
CLAUDE.md                                  # root auto-routing block for future sessions
.experiment-calibration/
  state.json
  research_context.md                      # project-specific understanding
  literature_baselines.md                  # paper/benchmark grounding for numeric predictions
  experiment_rubric.md
  experiment_memo.md
  feedback.md                              # skill-behavior feedback log for meta-calibration
  change_log.md                            # durable record of files created/edited/moved/deleted
  file_structure.md                        # current inspectable project structure snapshot
  ideas.md
  WORKFLOW.md
  STATUS.md
  hypotheses/
  predictions/
  experiments/
  reports/
  hooks/                                  # if hooks are enabled
  cache/                                  # local cache; do not commit
```

If you enable hooks, it also creates or updates:

```text
.claude/settings.json
.experiment-calibration/hooks/
```

## File change and structure tracking

Write-capable workflows keep two inspection files under `.experiment-calibration/`:

```text
change_log.md       records what files changed, why, and where to inspect them
file_structure.md   records the current experiment-calibration project tree
```

They are updated after durable file changes so later sessions can quickly review what happened.

## Metric grounding for numeric predictions

If a prediction contains concrete metric values, percentages, or benchmark comparisons, `experiment-predict` must first run metric grounding:

1. Read `.experiment-calibration/research_context.md`.
2. Read `.experiment-calibration/literature_baselines.md`.
3. If existing baselines are insufficient, use focused web search on public papers/benchmarks.
4. Write source, setting, metric, reported result, applicability, and caveats back to `.experiment-calibration/literature_baselines.md`.
5. Label each numeric prediction as `project`, `literature`, or `heuristic`.

If no sufficiently comparable sources are found, the numeric prediction must be labeled diagnostic/heuristic, not literature-grounded.

## Optional: install as global slash skills

If you want `/experiment-init`, `/experiment-predict`, and related commands available in any project, install the skills globally from this folder:

```bash
bash install.sh
```

Global installation is optional. For the drag-into-project workflow, use the local folder plus root `CLAUDE.md` routing block instead.

Do not run `install.sh` unless you explicitly want global skill registration.

## Core commands / intents

| Intent | Local route |
|---|---|
| initialize project | `experiment-calibration/skills/experiment-init/SKILL.md` |
| turn rough ideas into hypotheses | `experiment-calibration/skills/experiment-seed/SKILL.md` |
| score a hypothesis | `experiment-calibration/skills/experiment-score/SKILL.md` |
| preregister an experiment prediction | `experiment-calibration/skills/experiment-predict/SKILL.md` |
| record experiment execution | `experiment-calibration/skills/experiment-run/SKILL.md` |
| compare result to prediction | `experiment-calibration/skills/experiment-retro/SKILL.md` |
| evolve the rubric with replay | `experiment-calibration/skills/experiment-bump/SKILL.md` |
| show dashboard | `experiment-calibration/skills/experiment-status/SKILL.md` |

If globally installed, these may also be available as slash commands such as `/experiment-init` and `/experiment-status`.

## Response provenance and skill self-improvement

Experiment-calibration should make it visible when it is being used. For experiment-calibration tasks, responses should start with:

```text
Skill matched: experiment-calibration
Active protocol: <root | experiment-init | experiment-predict | experiment-retro | ...>
Instruction source:
- CLAUDE.md
- ./experiment-calibration/SKILL.md
- ./experiment-calibration/skills/<skill>/SKILL.md
```

The skill also uses a meta-calibration loop for itself. If the user corrects Claude's experiment-calibration behavior, the correction should be recorded in `.experiment-calibration/feedback.md`, classified, and translated into the smallest safe update to the relevant skill file, template, shared protocol, hook, or documentation.

Do not register or install global skills during this process unless the user explicitly asks.

## Invariants

1. Predict before observing results.
2. Blind scoring reads only the target hypothesis/proposal and `.experiment-calibration/experiment_rubric.md`.
3. Numeric predictions require metric grounding first.
4. Predictions are immutable; retrospectives append below the prediction section.
5. Rubric changes require replaying or marking affected historical samples.
6. Evidence lives in `.experiment-calibration/experiment_memo.md`, not in the blind-safe rubric.

## Reinstall hooks in an initialized project

After updating this package, refresh hook scripts in an existing research project:

```bash
bash install.sh --reinstall-hooks <project-dir>
```

This only updates `.experiment-calibration/hooks/`. It does not touch experiment data, predictions, reports, state, rubric files, or root `CLAUDE.md`.

## Uninstall global skills

```bash
bash uninstall.sh
```

Uninstall only removes globally installed skills from Claude Code/Codex skill directories. It does not touch any initialized research project or local drag-in folder.
