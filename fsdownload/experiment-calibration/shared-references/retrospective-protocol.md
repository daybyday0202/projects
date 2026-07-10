# Retrospective Protocol

A retrospective converts observed results into calibration signal.

## Inputs

- original prediction
- experiment record
- observed result
- relevant artifacts
- user interpretation

## Core comparison

Compare the result to:

- expected outcome
- minimum meaningful success threshold
- failure threshold
- decision rule
- predicted failure modes
- blind score rationale
- metric grounding validity for numeric predictions

## Retrospective sections

```text
Observed outcome:
Threshold verdict:
Prediction accuracy:
Main surprise:
Failure mode check:
Metric grounding check:
What the rubric over-weighted:
What the rubric under-weighted:
Decision:
Rubric bump candidate:
```

## Calibration sample counting

Count as a calibration sample only when:

- the prediction was written before results were known
- the result is concrete enough to compare to thresholds
- the retrospective has been appended or written

Do not count:

- reconstructed predictions
- post-hoc explanations
- experiments with no observable result
- predictions edited after observation

## Evidence routing

If a retrospective suggests changing the rubric, write concrete evidence to `.experiment-calibration/experiment_memo.md` or open a `/experiment-bump` workflow.

If a retrospective shows metric grounding was weak or non-comparable, update `.experiment-calibration/literature_baselines.md` or record a gap.

Do not write concrete outcomes into `.experiment-calibration/experiment_rubric.md`.
