# Prediction Immutability

Predictions are calibration records. They must stay fixed after they are written.

## Rule

The prediction section of any file in `.experiment-calibration/predictions/*.md` is immutable after creation.

Allowed changes:

- create a brand-new prediction file
- edit metadata above the first H2 when no prediction content is touched
- append results and retrospective below the retrospective heading
- create a `_redo.md` file for a new prediction attempt

Blocked changes:

- edit `## Prediction`, `## Experiment Prediction`, or `## 预测`
- overwrite an existing prediction file
- replace the original decision rule after results are known
- delete an embarrassing prediction

## Why

A prediction that can be rewritten after results is not a prediction. It is a story.

The calibration loop depends on preserving what was believed before observation.

## Hook enforcement

Claude Code projects can install:

```text
.experiment-calibration/hooks/prediction-immutability.sh
```

registered through:

```text
.claude/settings.json
```

The hook intercepts Edit and Write operations for `.experiment-calibration/predictions/*.md`.

## Retrospective location

Append result analysis under one of:

```text
## Retrospective
## Results / Retrospective
## 复盘
```

If the prediction was wrong, say so in the retrospective. Do not fix the original prediction.
