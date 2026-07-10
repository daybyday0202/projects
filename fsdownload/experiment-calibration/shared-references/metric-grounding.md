# Metric Grounding Protocol

Metric grounding happens before numeric experiment predictions.

The goal is to prevent Claude from presenting heuristic ranges as if they were literature-grounded benchmarks.

## Trigger

Run metric grounding before writing a prediction if the prediction includes any of:

- concrete metric values
- percentages
- expected accuracy / loss / forgetting / F1 / AUROC / runtime ranges
- benchmark comparisons
- claims like "this should be around X" or "literature suggests Y"

If the prediction is only qualitative, metric grounding can be skipped.

## Required inputs

Read project-specific context if present:

```text
.experiment-calibration/research_context.md
.experiment-calibration/literature_baselines.md
```

Also read the current hypothesis/proposal and `experiment_rubric.md` as needed.

## Existing baseline check

Before web search, check whether `literature_baselines.md` already covers:

- dataset
- task setting
- method or baseline
- backbone/model family
- metric
- evaluation protocol

If coverage is sufficient, use the existing baseline notes and cite the relevant section in the prediction.

## Web grounding

If baseline coverage is insufficient, run a focused web search before writing numeric predictions.

Search only public, non-private terms. Do not include private method names, private repository names, unpublished experiment details, credentials, or internal paths.

Build queries from:

```text
<dataset> <setting> <baseline/method> <metric>
<dataset> continual learning finetuning baseline accuracy forgetting
<class/domain/task setting> benchmark <metric>
```

Use a small first pass:

- 3-5 focused search queries
- 3-8 relevant sources

Prefer:

- dataset papers
- benchmark papers
- method papers with baseline tables
- surveys with quantitative comparisons
- official benchmark/project pages

## Extraction schema

For each usable source, extract:

```text
source title
URL or citation
setting
dataset
model/backbone
training/evaluation protocol
metric
reported result
applicability: high / medium / low
caveat
```

Do not invent values. If a source cannot be accessed or does not expose the needed table, mark it as partial.

## Applicability judgment

Do not copy a paper number directly into a prediction without comparing setup similarity.

Check:

- same dataset?
- same class/domain split?
- same model/backbone?
- same training budget?
- same continual-learning setting?
- replay/distillation/regularization present?
- task-aware or task-agnostic evaluation?
- metric definition equivalent?

Applicability meanings:

- `high`: close enough to inform numeric range
- `medium`: useful prior, but prediction needs caveat
- `low`: only supports direction/difficulty, not a direct numeric range

## Writeback

Update:

```text
.experiment-calibration/literature_baselines.md
```

with sources, usable priors, caveats, and search history.

## Prediction requirements

Every numeric range in the prediction must include:

- metric
- predicted range
- source type: `project` / `literature` / `heuristic`
- evidence
- applicability: high / medium / low / none
- caveat

If no sufficiently comparable sources are found, label the numeric prediction as:

```text
diagnostic / heuristic, not literature-grounded
```

## Timing rule

Metric grounding must happen before results are observed.

Never search after seeing results in order to retrofit the original prediction. Post-result literature comparison belongs in retrospective, not in the locked prediction section.
