# <Experiment title> — Prediction Log

> This file is created before observing results.
> The prediction section is immutable. Append results only under the retrospective section.

---

**Prediction ID**: `<YYYY-MM-DD_id_short>`
**Hypothesis Path**: `.experiment-calibration/hypotheses/<file>.md`
**Hypothesis Hash**: `sha256:<12 chars>`
**Rubric Version**: `<v0/v1/...>`
**Predicted at**: `<local ISO 8601>`
**Predicted by**: `claude` | `claude+user_override`
**Experiment Unit**: `<unit>`
**Observation Window**: `<N days or condition>`
**Prediction Status**: `blind`
**Metric Grounding Status**: `not-needed | existing-baseline | web-grounded | heuristic-only`
**Literature Baseline Snapshot**: `.experiment-calibration/literature_baselines.md#<section>` | `none`

---

## Input Snapshot

**Blind score snapshot**:

| Dimension | Score | Confidence | Reason |
|---|---:|---|---|
| scientific_value |  |  |  |

**Project context used by main prediction flow**:

- `.experiment-calibration/research_context.md`: `yes | no`
- `.experiment-calibration/literature_baselines.md`: `yes | no`

**User override**: `none`

---

## Metric Grounding

> Required when the prediction contains concrete metric values, percentages, benchmark comparisons, or literature-level performance claims.

| Metric | Predicted range | Source type | Evidence | Applicability | Caveat |
|---|---:|---|---|---|---|
| `<metric>` | `<range>` | `project | literature | heuristic` | `<source or baseline note>` | `high | medium | low | none` | `<why this source is or is not comparable>` |

**Grounding summary**:

```text
<What public/project evidence supports the numeric ranges. If no comparable source was found, say so directly and label the prediction diagnostic/heuristic.>
```

---

## Experiment Prediction

**Hypothesis**:

<The claim being tested.>

**Expected outcome**:

<What you expect to observe.>

**Minimum meaningful success threshold**:

<Smallest result that would make this worth acting on. Include source type for numeric thresholds.>

**Failure threshold**:

<Result below which the hypothesis should be considered unsupported. Include source type for numeric thresholds.>

**Confidence**: `low | medium | high`

**Prediction type**: `diagnostic | literature-grounded | hybrid`

**Predicted failure modes**:

- 

**Decision rule**:

```text
If ..., then ...
Otherwise, ...
```

**Key uncertainty being tested**:

<What this experiment is really trying to learn.>

---

## Retrospective

> Append results and retrospective here. Do not edit the prediction section above.

Pending results.
