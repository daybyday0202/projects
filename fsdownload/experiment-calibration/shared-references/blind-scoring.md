# Blind Scoring Protocol

Blind scoring exists to protect experiment judgment from hindsight and outcome leakage.

## Allowed context

A blind scorer may read only:

```text
<target hypothesis/proposal file>
.experiment-calibration/experiment_rubric.md
```

## Forbidden context

A blind scorer must not read:

```text
.experiment-calibration/state.json
.experiment-calibration/experiment_memo.md
.experiment-calibration/literature_baselines.md
.experiment-calibration/predictions/
.experiment-calibration/experiments/
.experiment-calibration/reports/
known results
advisor feedback
reviewer feedback
conversation summaries that mention outcomes
```

## Why this matters

If the scorer sees outcomes, it can rationalize a score that fits the result. That destroys the calibration signal.

The purpose of blind scoring is not to be perfectly objective. It is to preserve a clean input boundary so later retrospectives can measure what the judgment system actually believed before seeing results.

## Caller contract

When calling `experiment-score-blind`, pass only:

```text
hypothesis_path: .experiment-calibration/hypotheses/<file>.md
rubric_path: .experiment-calibration/experiment_rubric.md
```

Do not include:

- prior predictions
- actual results
- literature baselines
- project state
- user praise or disappointment
- advisor comments
- benchmark outcomes
- publication goals

## Sub-agent output

Return strict JSON with:

- `dimensions`
- per-dimension `score`
- per-dimension `confidence`
- one-line evidence from the hypothesis
- `self_check`
- `refusal`

The main context can render the JSON for the user.

## Rubric contamination

`.experiment-calibration/experiment_rubric.md` must be generic. If it contains concrete outcomes or historical experiment names, the blind scorer should flag `non_blind_warning` and lower confidence.

Evidence belongs in `.experiment-calibration/experiment_memo.md`.
