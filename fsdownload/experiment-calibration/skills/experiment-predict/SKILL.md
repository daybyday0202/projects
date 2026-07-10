---
name: experiment-predict
description: Create an immutable preregistered prediction for a research experiment before results are observed. Runs metric/literature grounding before numeric predictions. Trigger phrases: "实验前预测", "preregister", "predict this experiment".
argument-hint: <hypothesis-path>
allowed-tools: Read, Write, Edit, Bash(*), Agent, WebSearch, WebFetch
---

# /experiment-predict — preregister an experiment prediction

Write an immutable prediction before the experiment result is known.

## Preconditions

- `.experiment-calibration/state.json` exists.
- `.experiment-calibration/experiment_rubric.md` exists.
- A hypothesis/proposal file exists, usually under `.experiment-calibration/hypotheses/`.
- The user has not already shown the results for this experiment.

If results are already known, do not write a blind prediction. Offer a reconstructed retrospective instead.

## Workflow

### Phase 1: boundary check

Ask directly if needed:

```text
Have you already seen the result or any outcome proxy for this experiment?
```

If yes, stop blind prediction and switch to reconstructed mode.

### Phase 1.5: metric / literature grounding

Before writing any concrete numeric metric range, percentage, benchmark comparison, or literature-level performance claim, run metric grounding.

Use [../../shared-references/metric-grounding.md](../../shared-references/metric-grounding.md).

Read:

```text
.experiment-calibration/research_context.md
.experiment-calibration/literature_baselines.md
```

Check whether existing baseline notes cover the current experiment's:

- dataset
- task setting
- method or baseline
- model/backbone
- metric
- evaluation protocol

If coverage is insufficient, run focused web search before writing numeric prediction values.

Search rules:

- Use only public, non-private terms.
- Do not include private method names, private repository names, unpublished claims, credentials, or internal paths.
- Use 3-5 focused queries on dataset + setting + baseline/method + metric.
- Prefer papers, benchmark pages, official project pages, and result tables.

After search, update:

```text
.experiment-calibration/literature_baselines.md
```

with source, setting, dataset, backbone, metric, reported result, applicability, and caveat.

If no sufficiently comparable source is found, the numeric prediction may still be written, but it must be labeled:

```text
diagnostic / heuristic, not literature-grounded
```

Do not present Claude's heuristic ranges as literature-grounded.

### Phase 2: blind score anchor

Call `experiment-score-blind` with only:

```text
hypothesis_path: <path>
rubric_path: .experiment-calibration/experiment_rubric.md
```

Do not include state, historical reports, literature baseline notes, user expectations, or prior outcomes in the blind prompt.

### Phase 3: write prediction

Create:

```text
.experiment-calibration/predictions/YYYY-MM-DD_<id>_<short>.md
```

using `templates/prediction.template.md`.

The prediction must include:

- hypothesis
- experiment unit
- expected outcome
- metric grounding summary
- numeric threshold table when metrics are numeric
- source type for each numeric range: `project` / `literature` / `heuristic`
- applicability for each numeric range: `high` / `medium` / `low` / `none`
- minimum meaningful success threshold
- failure threshold
- confidence
- predicted failure modes
- decision rule
- planned observation window
- rubric version
- hypothesis hash
- blind score snapshot

The immutable section starts at one of these headings:

```text
## Prediction
## Experiment Prediction
## 预测
```

### Phase 4: update state

Read-modify-write `.experiment-calibration/state.json` atomically if using scripts; otherwise carefully edit JSON.

Update:

- `last_prediction_at`
- `last_metric_grounding_at` if metric grounding searched or updated baseline notes
- `last_change_log_at` after recording the prediction and any baseline edits
- `last_structure_snapshot_at` because a prediction file was created
- append prediction file to `active_predictions`
- append prediction file to `pending_retros` if the experiment is expected to produce results later

### Phase 4.5: update change tracking

Append an entry to `.experiment-calibration/change_log.md` covering the prediction file, any `literature_baselines.md` edits, and the `state.json` fields changed. Refresh `.experiment-calibration/file_structure.md` because a prediction file was created.

Use [../../shared-references/change-tracking.md](../../shared-references/change-tracking.md).

### Phase 5: next instruction

Tell the user to run `/experiment-run` when the experiment starts or is executed, and `/experiment-retro` when results are available.

## Reconstructed mode

If the user already knows the result, write only with explicit labeling:

```text
Reconstructed retrospective — NOT a blind prediction
```

Do not count it as a calibration sample.

## Refusals

- Refuse to overwrite an existing prediction file.
- Refuse to edit the prediction section after it is written.
- Refuse to call a known-result note a blind prediction.
- Refuse to claim a numeric prediction is literature-grounded unless sources were read or already exist in `.experiment-calibration/literature_baselines.md`.
- Refuse to invent paper numbers, benchmark results, or citations.
