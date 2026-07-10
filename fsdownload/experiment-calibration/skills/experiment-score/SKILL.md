---
name: experiment-score
description: Score a hypothesis/proposal against the current experiment rubric. Prefer blind sub-agent scoring for an uncontaminated anchor. Trigger phrases: "score hypothesis", "打分这个实验", "评估这个 hypothesis".
argument-hint: <hypothesis-path>
allowed-tools: Read, Edit, Grep, Glob, Agent
---

# /experiment-score — score a hypothesis

Score one research hypothesis/proposal against `.experiment-calibration/experiment_rubric.md`.

## Preconditions

- `.experiment-calibration/state.json` exists.
- `.experiment-calibration/experiment_rubric.md` exists.
- A target hypothesis/proposal path is provided.

If state is missing, route to `/experiment-init`.

## Default mode

Default to a blind anchor:

1. Spawn `experiment-score-blind` in an isolated context.
2. Pass only:
   - `hypothesis_path: <target>`
   - `rubric_path: .experiment-calibration/experiment_rubric.md`
3. Do not include historical results, user expectations, reports, or conversation summaries in the blind task prompt.

## Main-context review

After blind JSON returns, render a human-readable table:

```text
dimension | score | confidence | reason
```

Then add:

- composite / total score if the rubric defines weights
- strongest reason to run the experiment
- strongest reason not to run it
- what would make the hypothesis score materially higher
- whether it is ready for `/experiment-predict`

## No durable mutation by default

Scoring alone should not write files or update state. If the user wants to save a score, ask whether to append a score snapshot to the hypothesis file or proceed to `/experiment-predict`.

If a score snapshot is appended to a hypothesis file, also append an entry to `.experiment-calibration/change_log.md`. Refresh `.experiment-calibration/file_structure.md` only if a new file was created. Use [../../shared-references/change-tracking.md](../../shared-references/change-tracking.md).

## Contamination handling

If the main conversation has already included results, say so. You may still provide a non-blind assessment, but do not label it blind.

If the blind sub-agent reports contamination, surface that warning clearly and recommend cleaning `.experiment-calibration/experiment_rubric.md` or moving evidence to `.experiment-calibration/experiment_memo.md`.

## Refusals

- Refuse to call blind scoring with `.experiment-calibration/predictions/`, `.experiment-calibration/experiments/`, `.experiment-calibration/reports/`, `.experiment-calibration/state.json`, or `.experiment-calibration/experiment_memo.md` in the prompt.
- Refuse to score after known results as if it were a preregistered blind score.
