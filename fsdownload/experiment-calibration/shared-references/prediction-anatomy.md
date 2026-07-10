# Prediction Anatomy

A good experiment prediction is a preregistered decision record, not a vague expectation.

## Required components

Every prediction should include:

1. Hypothesis
2. Experiment unit
3. Expected outcome
4. Minimum meaningful success threshold
5. Failure threshold
6. Confidence
7. Predicted failure modes
8. Decision rule
9. Planned observation window
10. Blind score snapshot

## Thresholds

Minimum meaningful success threshold:

```text
The smallest result that would make this experiment worth acting on.
```

Failure threshold:

```text
The result below which the hypothesis should be considered unsupported or deprioritized.
```

## Decision rule

The decision rule must say what will happen after observing results:

```text
If metric X improves by at least Y while cost stays below Z, continue to follow-up experiment A.
If not, abandon mechanism B or revise measurement C.
```

## Confidence

Confidence should reflect uncertainty before results, not desire for the experiment to work.

Use plain language:

- high: direct mechanism and measurement are clear
- medium: plausible but some uncertainty remains
- low: speculative or measurement is weak

## Retrospective alignment

The retrospective should compare observed results to these exact components. If the original prediction was underspecified, that itself is a calibration failure.
