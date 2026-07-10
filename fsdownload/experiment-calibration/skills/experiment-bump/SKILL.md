---
name: experiment-bump
description: Evolve .experiment-calibration/experiment_rubric.md from retrospective evidence, with replay debt tracking before promotion. Trigger phrases: "升级实验 rubric", "bump rubric", "update experiment rubric".
argument-hint: [--proposal-only]
allowed-tools: Read, Write, Edit, Glob, Grep, Agent
---

# /experiment-bump — rubric evolution

Update the experiment rubric only when evidence supports a better judgment rule.

## Preconditions

- `.experiment-calibration/state.json` exists.
- `.experiment-calibration/experiment_rubric.md` exists.
- `.experiment-calibration/experiment_memo.md` exists or retrospectives provide evidence.

## Key separation

- `.experiment-calibration/experiment_rubric.md`: current blind-safe scoring tool. Generic rules only.
- `.experiment-calibration/experiment_memo.md`: concrete evidence, failures, result numbers, advisor feedback, and reasons for rubric changes.

Do not move concrete evidence into the rubric.

## Workflow

### Phase 1: collect evidence

Read:

- `.experiment-calibration/experiment_memo.md`
- relevant retrospective sections
- existing `.experiment-calibration/experiment_rubric.md`
- `.experiment-calibration/state.json`

Identify recurring prediction errors:

- overestimated feasibility
- weak measurement plan
- low signal strength despite plausible mechanism
- high cost / low decision value
- underspecified failure threshold
- mechanism unclear despite good metric target

### Phase 2: propose change

For each proposed rubric change, write:

```text
Current rule:
Observed failure pattern:
New rule:
Affected dimensions:
Expected effect on historical scores:
Historical samples that must be replayed:
Risk of overfitting:
```

### Phase 3: replay requirement

Before promoting the rubric version:

1. Mark affected predictions/experiments in `rubric_replay_debt`.
2. Re-score historical hypotheses where the original hypothesis text exists.
3. Compare whether the new scoring better explains observed outcomes.
4. If replay is incomplete, keep the bump as a proposal rather than a promoted version.

### Phase 4: edit rubric

Only after replay is satisfied or explicitly documented as pending:

- edit `.experiment-calibration/experiment_rubric.md`
- bump `rubric_version` in `.experiment-calibration/state.json`
- set `last_bump_at`
- set `calibration_samples_at_last_bump`
- clear or update relevant replay debt

### Phase 5: memo

Append a bump memo to `.experiment-calibration/experiment_memo.md` with evidence and replay result.

### Phase 6: update change tracking

Append an entry to `.experiment-calibration/change_log.md` covering rubric edits, memo append, replay debt updates, and `state.json` fields changed. Refresh `.experiment-calibration/file_structure.md` only if files were created, deleted, renamed, or moved.

Use [../../shared-references/change-tracking.md](../../shared-references/change-tracking.md).

## Output

End with:

```text
Bump status: proposed | promoted | blocked
Reason:
Replay debt:
Next action:
```

## Refusals

- Refuse to upgrade the rubric without replaying or marking affected history.
- Refuse to keep old disproven observations in the rubric as a history archive.
- Refuse to put concrete experiment outcomes into `.experiment-calibration/experiment_rubric.md`.
- Refuse to make paper/submission criteria part of the MVP rubric.
