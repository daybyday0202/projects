---
name: experiment-status
description: Read-only dashboard for experiment-calibration projects. Shows active predictions, experiments, pending retrospectives, rubric version, replay debt, hook status, and change-tracking freshness.
argument-hint: [--short]
allowed-tools: Read, Glob, Grep
---

# /experiment-status — project dashboard

Show the current experiment calibration state without modifying files.

## Preconditions

None. If `.experiment-calibration/state.json` is missing, say the project is not initialized and suggest `/experiment-init`.

## Read-only inputs

- `.experiment-calibration/state.json`
- `.experiment-calibration/STATUS.md` if present
- `.experiment-calibration/predictions/` file list
- `.experiment-calibration/experiments/` file list
- `.experiment-calibration/reports/` file list
- `.experiment-calibration/change_log.md` if present
- `.experiment-calibration/file_structure.md` if present
- optionally `.experiment-calibration/experiment_rubric.md` version header
- optionally `.experiment-calibration/literature_baselines.md` freshness for numeric prediction readiness

Do not write or edit files.

## Dashboard sections

Render a concise status report:

```text
Experiment Calibration Status

Rubric: vN
Calibration samples: N
Hooks installed: true/false
Active predictions: N
Active experiments: N
Pending retrospectives: N
Overdue retrospectives: N
Rubric replay debt: N
Last metric grounding: <date or none>
Last run: <date or none>
Last retro: <date or none>
Last bump: <date or none>
Last change log update: <date or none>
Last structure snapshot: <date or none>
```

Then list:

- next prediction to run
- next retrospective due
- oldest replay debt item
- latest change-log entry path and timestamp
- structure snapshot path and timestamp
- one recommended next action

## Warnings

Warn if:

- hooks are not installed
- state schema is missing or unknown
- `.experiment-calibration/experiment_rubric.md` appears to contain concrete outcomes
- `.experiment-calibration/experiment_memo.md` is missing
- `.experiment-calibration/literature_baselines.md` is missing or empty when numeric prediction is requested
- `.experiment-calibration/change_log.md` or `.experiment-calibration/file_structure.md` is missing in an initialized project
- `pending_retros` references deleted files
- replay debt exists after a promoted rubric bump

## Refusals

- Do not mutate state to fix inconsistencies in status mode.
- Do not summarize paper progress unless the user explicitly asks; this dashboard is experiment-first.
