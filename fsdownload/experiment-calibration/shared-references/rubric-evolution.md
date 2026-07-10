# Rubric Evolution Protocol

The rubric is the current judgment tool. It is not a historical archive.

## File separation

```text
.experiment-calibration/experiment_rubric.md   blind-safe current scoring rules
.experiment-calibration/experiment_memo.md     evidence, result examples, failed assumptions, bump rationale
```

Concrete outcomes belong in `.experiment-calibration/experiment_memo.md`, not in the rubric.

## When to bump

Consider a bump when retrospectives show repeated patterns:

- high-scored ideas fail for the same reason
- low-scored ideas succeed for the same reason
- feasibility is repeatedly underestimated or overestimated
- measurement quality predicts outcomes better than expected
- mechanism clarity matters more than the current rubric says
- execution cost overwhelms scientific value

## Bump proposal format

```text
Current rule:
Observed evidence:
Failure pattern:
Proposed new rule:
Affected dimensions:
Affected historical samples:
Replay result:
Promotion decision:
```

## Replay requirement

Before promoting a rubric version:

1. Identify affected historical hypotheses/predictions.
2. Re-score them under the proposed rubric where source text exists.
3. Check whether the new rubric better explains observed outcomes.
4. If replay is incomplete, record `rubric_replay_debt` in `.experiment-calibration/state.json`.

## Promotion

A promoted bump must:

- update `.experiment-calibration/experiment_rubric.md`
- append evidence and rationale to `.experiment-calibration/experiment_memo.md`
- update `rubric_version`
- update `last_bump_at`
- update or clear replay debt

## Anti-patterns

Do not:

- keep old disproven observations in the rubric for history
- change weights because one recent result was surprising
- put advisor feedback into the blind-safe rubric
- add paper acceptance criteria to the MVP experiment rubric
