---
name: experiment-score-blind
description: INTERNAL sub-agent for blind experiment hypothesis scoring. Not user-facing. Reads only the target hypothesis/proposal and .experiment-calibration/experiment_rubric.md. Refuses contaminated paths and returns strict JSON.
argument-hint: <hypothesis-path> <experiment-rubric-path>
allowed-tools: Read, Grep
---

# /experiment-score-blind — blind scoring channel

This is an internal sub-agent skill. It should be called by `/experiment-score`, `/experiment-predict`, or `/experiment-bump`, not directly by the user.

A main conversation may already contain outcomes, preferences, or historical context. This sub-agent exists to score from a clean input boundary.

## Allowed inputs

Only two files may be read:

1. The target hypothesis/proposal file.
2. `.experiment-calibration/experiment_rubric.md`.

No other file is needed for blind scoring.

## Forbidden inputs

Hard-refuse or flag contamination for:

| Path / signal | Reason | refusal_code |
|---|---|---|
| `.experiment-calibration/state.json` | contains progress and prior state | `blocked_contaminated_input` |
| `.experiment-calibration/experiment_memo.md` | contains evidence and outcomes | `blocked_experiment_memo` |
| `.experiment-calibration/change_log.md` | may reveal what files were created or edited after outcomes | `blocked_contaminated_input` |
| `.experiment-calibration/file_structure.md` | may reveal result/report existence and experiment progress | `blocked_contaminated_input` |
| `.experiment-calibration/predictions/*.md` | may contain retrospectives and prior bets | `blocked_contaminated_input` |
| `.experiment-calibration/experiments/**` | may contain execution records and results | `blocked_contaminated_input` |
| `.experiment-calibration/reports/**` | contains observed results | `blocked_contaminated_input` |
| advisor / reviewer feedback | post-hoc external signal | `blocked_contaminated_input` |
| known success/failure outcomes | destroys blind judgment | `blocked_contaminated_input` |

If the task prompt includes a forbidden path or outcome facts, return JSON with `refusal` set and do not read the forbidden file.

## Rubric contamination self-check

After reading `.experiment-calibration/experiment_rubric.md`, check whether it appears to contain outcome-like evidence such as concrete experiment names, actual result numbers, "failed because", "advisor said", "reviewer said", "observed", or "actual result".

If contamination is detected:

- set `self_check.any_contamination_signal: true`
- set `refusal: "non_blind_warning"`
- still score if possible
- lower dimension confidence where affected
- include a short `contamination_note`

## Scoring dimensions

Use the dimensions and weights defined in `.experiment-calibration/experiment_rubric.md`. If the rubric is unclear, fall back to v0 dimensions:

- scientific_value
- falsifiability
- measurability
- feasibility
- mechanistic_clarity
- expected_signal_strength
- execution_cost
- decision_value

Score each dimension from 0 to 5.

Confidence enum:

- `high`: direct evidence in the hypothesis/proposal
- `medium`: reasonable inference
- `low`: weak signal or underspecified proposal

## Output format

Return only valid JSON. No markdown fences.

```json
{
  "subagent_version": "v1",
  "rubric_version": "v0",
  "hypothesis_path": ".experiment-calibration/hypotheses/2026-05-16_abcd1234_example.md",
  "hypothesis_hash": "sha256:<12 chars>",
  "scored_at": "<local ISO 8601 with timezone>",
  "dimensions": {
    "scientific_value": {
      "score": 4,
      "confidence": "medium",
      "reason": "tests a mechanistic claim, not only a metric gain"
    }
  },
  "input_status": {
    "rubric_read": true,
    "hypothesis_read": true,
    "any_other_file_read": false
  },
  "self_check": {
    "saw_results": false,
    "saw_retro": false,
    "saw_advisor_feedback": false,
    "any_contamination_signal": false
  },
  "contamination_note": null,
  "refusal": null
}
```

Valid refusal values:

- `blocked_contaminated_input`
- `blocked_experiment_memo`
- `hypothesis_path_invalid`
- `rubric_unparseable`
- `non_blind_warning`

## Refusals

- Refuse to read historical predictions to get calibration context.
- Refuse to read experiment reports to better judge the hypothesis.
- Refuse to output a markdown table; the caller can render JSON.
- Refuse to use known results as scoring evidence.
