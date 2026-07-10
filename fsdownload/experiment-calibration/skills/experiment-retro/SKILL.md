---
name: experiment-retro
description: Compare observed experiment results against the preregistered prediction and extract rubric-learning evidence. Trigger phrases: "实验复盘", "retro experiment", "results are in".
argument-hint: <prediction-path|experiment-folder>
allowed-tools: Read, Write, Edit, Glob, Bash(*)
---

# /experiment-retro — result retrospective

Use observed results to calibrate research judgment.

## Preconditions

- A prediction file or experiment folder is provided.
- Results are now available.
- The original prediction section must remain unchanged.

## Workflow

### Phase 1: collect prediction and result

Read:

- the target prediction file
- linked experiment record if present
- user-provided results or report artifacts

Do not edit the prediction section.

### Phase 2: compare prediction vs outcome

Extract:

- expected outcome
- minimum meaningful success threshold
- failure threshold
- decision rule
- predicted failure modes
- observed result
- whether the decision rule fired
- where the prediction was directionally wrong

### Phase 3: append retrospective

Append below:

```text
## Retrospective
## Results / Retrospective
## 复盘
```

Include:

```text
Observed outcome:
Threshold verdict:
Prediction accuracy:
Main surprise:
Failure mode check:
What the rubric over-weighted:
What the rubric under-weighted:
Follow-up decision:
Rubric bump candidate:
```

### Phase 4: write report

Write or update:

```text
.experiment-calibration/reports/YYYY-MM-DD_<id>_<short>_report.md
```

or the linked experiment folder's `report.md`.

### Phase 5: update state

Update `.experiment-calibration/state.json`:

- increment `calibration_samples` only for true preregistered predictions
- set `last_retro_at`
- remove completed item from `pending_retros`
- remove completed item from `active_predictions` / `active_experiments` if appropriate
- `last_change_log_at` after recording report, retrospective, memo, and state changes
- `last_structure_snapshot_at` if a new report file was created
- append to `rubric_replay_debt` if the retro reveals a likely rubric flaw

### Phase 5.5: update change tracking

Append an entry to `.experiment-calibration/change_log.md` covering the retrospective append, report file, memo append if any, and `state.json` fields changed. Refresh `.experiment-calibration/file_structure.md` when a report file is created.

Use [../../shared-references/change-tracking.md](../../shared-references/change-tracking.md).

### Phase 6: memo routing

If the retrospective produces concrete evidence for changing the rubric, append the evidence to `.experiment-calibration/experiment_memo.md` or tell the user to run `/experiment-bump`.

Do not put concrete outcome evidence into `.experiment-calibration/experiment_rubric.md`.

## Refusals

- Refuse to modify the prediction section.
- Refuse to count reconstructed or post-hoc predictions as true calibration samples.
- Refuse to erase failed experiments from the record.
