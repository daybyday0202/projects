# Experiment Calibration Workflow

This project uses experiment calibration:

```text
idea -> hypothesis -> score -> metric grounding -> predict -> run -> retro -> bump rubric
```

## Files

All runtime files live under `.experiment-calibration/`:

- `.experiment-calibration/ideas.md`: rough idea inbox
- `.experiment-calibration/research_context.md`: project-specific research understanding
- `.experiment-calibration/literature_baselines.md`: paper/benchmark grounding for numeric predictions
- `.experiment-calibration/hypotheses/`: structured hypotheses and proposals
- `.experiment-calibration/predictions/`: immutable preregistered predictions
- `.experiment-calibration/experiments/`: execution records
- `.experiment-calibration/reports/`: observed results and retrospectives
- `.experiment-calibration/experiment_rubric.md`: blind-safe scoring tool
- `.experiment-calibration/experiment_memo.md`: evidence and rubric-change rationale
- `.experiment-calibration/change_log.md`: durable record of files created, edited, moved, or deleted
- `.experiment-calibration/file_structure.md`: current inspectable project structure snapshot
- `.experiment-calibration/state.json`: shared state

## Common actions

```text
实验初始化
seed hypotheses from .experiment-calibration/ideas.md
score .experiment-calibration/hypotheses/<file>.md
preregister .experiment-calibration/hypotheses/<file>.md
record experiment run for .experiment-calibration/predictions/<file>.md
retro .experiment-calibration/predictions/<file>.md
升级实验 rubric
实验状态
```

## Rules

1. Predict before observing results.
2. Never edit the prediction section after results are known.
3. If a prediction includes concrete numeric metrics, run metric grounding first.
4. Keep evidence out of `.experiment-calibration/experiment_rubric.md`.
5. Use `.experiment-calibration/experiment_memo.md` for concrete outcomes and bump rationale.
6. Rubric changes require replay or replay debt.
7. Durable file changes should be recorded in `.experiment-calibration/change_log.md`; tree changes should refresh `.experiment-calibration/file_structure.md`.
