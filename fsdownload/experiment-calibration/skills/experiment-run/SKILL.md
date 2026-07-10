---
name: experiment-run
description: Register that a predicted experiment has started, been executed, or produced raw result artifacts. Trigger phrases: "记录实验", "experiment run", "I ran this experiment".
argument-hint: <prediction-path> [--started|--completed]
allowed-tools: Read, Write, Edit, Bash(*)
---

# /experiment-run — record experiment execution

Register execution state for an experiment. This skill is about traceability, not automating the experiment itself.

## Preconditions

- `.experiment-calibration/state.json` exists.
- A prediction file should exist unless the user explicitly says this is an ad-hoc experiment.

## Workflow

### Phase 1: identify the experiment

Ask for or infer:

- linked prediction file
- hypothesis file
- experiment title
- run date/time
- status: planned, started, completed, failed, cancelled
- result artifact path if already known

If the user has results already, do not modify the prediction section. Direct result interpretation belongs in `/experiment-retro`.

### Phase 2: create experiment folder

Create:

```text
.experiment-calibration/experiments/YYYY-MM-DD_<id>_<short>/experiment.md
```

Use `templates/experiment.template.md` and include:

- experiment ID
- linked hypothesis
- linked prediction
- status
- method summary
- variables / conditions
- measurement plan
- artifact paths
- run log

### Phase 3: update state

Update `.experiment-calibration/state.json`:

- `last_experiment_run_at`
- `last_change_log_at` after recording the run file and state changes
- `last_structure_snapshot_at` because an experiment folder/file was created or updated
- append or update `active_experiments`
- link experiment folder to prediction path

### Phase 3.5: update change tracking

Append an entry to `.experiment-calibration/change_log.md` covering the experiment record and `state.json` fields changed. Refresh `.experiment-calibration/file_structure.md` when a new experiment folder or artifact path is added.

Use [../../shared-references/change-tracking.md](../../shared-references/change-tracking.md).

If status is completed and results are available, remind the user to run `/experiment-retro`.

## Rules

- Do not back-edit the prediction section.
- Do not count calibration samples here; only `/experiment-retro` should do that after comparing prediction to outcome.
- Do not create a paper or manuscript task from an experiment run.

## Refusals

- Refuse to hide failed or cancelled runs. Failed execution is still useful calibration evidence.
- Refuse to rewrite the preregistered decision rule after execution starts.
