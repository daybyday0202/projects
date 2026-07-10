---
name: experiment-init
description: Initialize a research project for experiment calibration. Creates the .experiment-calibration runtime directory, state file, research context, literature baselines, rubric/memo split, feedback log, change log, file-structure snapshot, root CLAUDE.md routing block, and optional hooks. Trigger phrases: "实验初始化", "experiment init", "setup experiment calibration".
argument-hint: [--retro-window-days N]
allowed-tools: Bash(*), Read, Write, Edit, Glob
---

# /experiment-init — project onboarding

Initialize the current directory as an experiment-calibration research project.

The current directory is the user's research project, not the skill package source.

## Goal

Get the project from zero to ready for its first preregistered experiment prediction.

## Workflow

### Phase 0: detect current state

1. Check for `.experiment-calibration/state.json`.
2. If it exists, tell the user the project appears initialized and ask for explicit confirmation before any overwrite.
3. If `.experiment-calibration/` or core runtime files exist but `state.json` is missing, explain that the project is partially initialized and ask whether to infer state or reset.
4. Do not silently overwrite existing research files.

### Phase 1: explain the system

Tell the user:

```text
Experiment Calibration turns experiment judgment into a recorded loop:
idea -> hypothesis -> prediction -> run -> result -> retrospective -> rubric update.

The first few predictions will be rough. That is expected. The value is not early accuracy; the value is building a clean calibration record.

This MVP is experiment-first. It will not start with paper writing, submission prediction, or reviewer feedback workflows.
```

### Phase 2: ask onboarding questions one at a time

Ask one question, wait for the answer, then ask the next.

1. Research area / project type.
2. Primary experiment unit.
   - Examples: model run, ablation, wet-lab assay, user study, benchmark comparison, prototype test.
3. Default retrospective window.
   - Default: 7 days if the user is unsure.
4. Hook installation.
   - Default: yes.
   - Explain that hooks protect prediction immutability but are optional.

### Phase 3: create runtime scaffold

Create and explain each item under `.experiment-calibration/`:

```text
.experiment-calibration/state.json                    shared runtime state
.experiment-calibration/research_context.md           project-specific research understanding
.experiment-calibration/literature_baselines.md       public paper/benchmark grounding for numeric predictions
.experiment-calibration/experiment_rubric.md          blind-safe scoring criteria
.experiment-calibration/experiment_memo.md            evidence and rubric-change rationale; not blind-safe
.experiment-calibration/ideas.md                      rough idea backlog
.experiment-calibration/feedback.md                   feedback log for improving this skill from real interactions
.experiment-calibration/change_log.md                 durable record of files created/edited/moved/deleted by this skill
.experiment-calibration/file_structure.md             current inspectable project structure snapshot
.experiment-calibration/WORKFLOW.md                   workflow guide
.experiment-calibration/STATUS.md                     dashboard placeholder
.experiment-calibration/hypotheses/                   structured hypotheses and proposals
.experiment-calibration/predictions/                  immutable preregistration logs
.experiment-calibration/experiments/                  execution records
.experiment-calibration/reports/                      results and retrospective reports
.experiment-calibration/hooks/                        optional project-local hook scripts
.experiment-calibration/cache/                        local cache; do not commit
```

Add `.gitkeep` to empty committed directories if needed. Do not put runtime data inside the `experiment-calibration/` skill package folder.

### Phase 3.5: create or merge root CLAUDE.md routing block

The local `experiment-calibration/` folder is not automatically discovered by Claude Code just because it contains `SKILL.md`. To make future sessions auto-route experiment tasks to this local package, initialize the target project's root `CLAUDE.md`.

Use `templates/CLAUDE.template.md` as the source block.

Rules:

1. If root `CLAUDE.md` does not exist, create it with the template block.
2. If root `CLAUDE.md` exists and does not contain `<!-- experiment-calibration:start -->`, append the template block to the end.
3. If root `CLAUDE.md` already contains both markers, replace only the marked block:
   - `<!-- experiment-calibration:start -->`
   - `<!-- experiment-calibration:end -->`
4. Never overwrite unrelated user instructions in `CLAUDE.md`.
5. Explain to the user that root `CLAUDE.md` is the auto-entrypoint for future Claude Code sessions; the plugin folder itself does not need an internal `CLAUDE.md`.

After this step, future sessions can route tasks like "实验状态" or "实验前预测" through `./experiment-calibration/SKILL.md` without the user repeating the full instruction.

The merged block also enables response provenance and meta-calibration: future experiment-calibration responses should say which protocol they are using, and user corrections should be recorded into `.experiment-calibration/feedback.md` and translated into skill updates when safe.

### Phase 3.6: create context, feedback, and tracking logs

Create:

```text
.experiment-calibration/research_context.md      from templates/research_context.template.md
.experiment-calibration/literature_baselines.md  from templates/literature_baselines.template.md
.experiment-calibration/feedback.md              from templates/feedback.template.md
.experiment-calibration/change_log.md            from templates/change_log.template.md
.experiment-calibration/file_structure.md        from templates/file_structure.template.md
```

`research_context.md` captures project-specific understanding.

`literature_baselines.md` captures public paper/benchmark grounding for numeric predictions.

`feedback.md` is for improving the skill itself, not for experiment results. Experiment outcomes still belong in `experiment_memo.md`, reports, and retrospectives.

`change_log.md` records durable file modifications made by experiment-calibration workflows.

`file_structure.md` records the current project structure relevant to experiment calibration. Update it after init creates the scaffold.

Use [../../shared-references/change-tracking.md](../../shared-references/change-tracking.md) for the entry format and snapshot rules.

### Phase 4: write initial state

Write `.experiment-calibration/state.json` using schema `1.0`:

```json
{
  "schema_version": "1.0",
  "skill_version": "1.0.0",
  "rubric_version": "v0",
  "research_area": "<user answer or null>",
  "experiment_unit": "<user answer or null>",
  "retro_window_days": 7,
  "data_layer": "markdown",
  "runtime_dir": ".experiment-calibration",
  "hooks_installed": false,
  "calibration_samples": 0,
  "calibration_samples_at_last_bump": 0,
  "active_predictions": [],
  "active_experiments": [],
  "pending_retros": [],
  "rubric_replay_debt": [],
  "last_prediction_at": null,
  "last_metric_grounding_at": null,
  "last_experiment_run_at": null,
  "last_retro_at": null,
  "last_bump_at": null,
  "last_change_log_at": "<local ISO 8601 with timezone>",
  "last_structure_snapshot_at": "<local ISO 8601 with timezone>",
  "initialized_at": "<local ISO 8601 with timezone>"
}
```

Use local ISO 8601 with timezone, not a UTC `Z` suffix unless that is the user's local timezone representation.

### Phase 5: optional hooks

If the user accepts hooks:

1. Copy `prediction-immutability.sh`, `session-start.sh`, and `log-event.sh` into `.experiment-calibration/hooks/`.
2. Create or merge `.claude/settings.json` hook entries using `${CLAUDE_PROJECT_DIR}/.experiment-calibration/hooks/`.
3. Set `hooks_installed: true` in `.experiment-calibration/state.json`.

If hook setup fails, do not claim success. Explain the failure and mark `hooks_installed: false`.

### Phase 6: next actions

End by telling the user they can next say:

```text
实验状态
seed hypotheses from .experiment-calibration/ideas.md
score .experiment-calibration/hypotheses/<file>.md
preregister .experiment-calibration/hypotheses/<file>.md
record experiment run for .experiment-calibration/predictions/<file>.md
retro .experiment-calibration/predictions/<file>.md
experiment status
```

Also tell the user that future Claude Code sessions should automatically see the root `CLAUDE.md` routing block, so they normally do not need to repeat "read experiment-calibration/SKILL.md" after initialization.

## Key rules

- Ask onboarding questions one at a time.
- Create or merge the root `CLAUDE.md` experiment-calibration block during init.
- Never overwrite unrelated root `CLAUDE.md` instructions; only replace the marked experiment-calibration block.
- Write runtime data under `.experiment-calibration/`, not into the `experiment-calibration/` skill package.
- Keep `.experiment-calibration/experiment_rubric.md` generic and blind-safe.
- Keep concrete outcomes and evidence in `.experiment-calibration/experiment_memo.md`.
- Record user corrections about skill behavior in `.experiment-calibration/feedback.md` and update the relevant skill/template/protocol file when safe.
- Record init-created files in `.experiment-calibration/change_log.md` and write the initial `.experiment-calibration/file_structure.md` snapshot.
- Do not add paper/submission workflows during init.
