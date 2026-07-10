---
name: experiment-seed
description: Convert rough research ideas into structured experiment hypotheses/proposals. Trigger phrases: "找实验想法", "seed hypotheses", "turn ideas into hypotheses".
argument-hint: [ideas-path]
allowed-tools: Read, Write, Edit, Glob
---

# /experiment-seed — hypothesis seeding

Turn rough notes into experiment candidates that can later be scored and preregistered.

## Preconditions

- `.experiment-calibration/state.json` should exist.
- `.experiment-calibration/ideas.md` is the default source unless the user provides another path.
- If the project is not initialized, route to `/experiment-init`.

## Inputs

- Optional `ideas-path`.
- User-provided rough ideas in conversation.

## Workflow

### Phase 1: collect source material

Read only the requested ideas file or the user's pasted ideas. Do not read results, reports, or historical predictions unless the user explicitly asks for non-blind context.

### Phase 2: produce candidate hypotheses

For each promising idea, produce:

```text
Title:
Hypothesis:
Mechanism:
Experiment unit:
Manipulation / intervention:
Measurement:
Minimum meaningful success threshold:
Failure threshold:
Main uncertainty:
Expected cost:
Why now:
```

### Phase 3: rank candidates

Rank candidates by experiment value, not publication value:

- falsifiability
- measurability
- feasibility
- signal strength
- decision value
- execution cost
- learning value if it fails

### Phase 4: write only with consent

Ask which candidates the user wants to save. If they approve, write selected candidates to `.experiment-calibration/hypotheses/YYYY-MM-DD_<id>_<short>.md` using `templates/hypothesis.template.md` as the structure.

Do not write files silently.

### Phase 5: update change tracking

After writing hypothesis files, append an entry to `.experiment-calibration/change_log.md` and refresh `.experiment-calibration/file_structure.md` because the tree changed.

Use [../../shared-references/change-tracking.md](../../shared-references/change-tracking.md).

## Output

Show a short table:

```text
candidate | hypothesis | primary uncertainty | suggested next action
```

Then recommend 1-3 candidates for scoring.

## Refusals

- Do not turn this into paper ideation by default.
- Do not claim a hypothesis is promising because it is publishable; ground the recommendation in experiment signal and learning value.
- Do not read `.experiment-calibration/reports/` or outcome-heavy files for a blind seed unless the user explicitly requests a retrospective/non-blind session.
