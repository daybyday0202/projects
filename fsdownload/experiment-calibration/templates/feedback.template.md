# Feedback Log

Use this file to turn interaction feedback into skill improvements.

Do not treat feedback as a one-off chat correction. If the user corrects behavior that should change future runs, record it here and update the relevant instruction file.

## Feedback entry template

```markdown
## <date> — <short title>

### User feedback

<verbatim or close paraphrase of what the user corrected or requested>

### Actual behavior

<what Claude did or would have done>

### Expected behavior

<what should happen next time>

### Classification

- routing / root protocol / sub-skill / template / hook / docs / state schema

### Files to update

- `CLAUDE.md` or `experiment-calibration/templates/CLAUDE.template.md` for routing and project-entry behavior
- `experiment-calibration/SKILL.md` for package-wide protocol
- `experiment-calibration/skills/<skill>/SKILL.md` for one workflow
- `experiment-calibration/templates/<file>` for generated file shape
- `experiment-calibration/shared-references/<file>` for cross-skill rules
- `experiment-calibration/hooks/<file>` for enforcement
- `.experiment-calibration/feedback.md` for project-local behavior feedback
- `.experiment-calibration/research_context.md` for project-specific facts
- `.experiment-calibration/literature_baselines.md` for paper/benchmark metric grounding

### Change made

<what was changed, or proposed if not yet applied>

### Regression prompt

<short prompt to test the corrected behavior>
```

## Entries

