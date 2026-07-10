<!-- experiment-calibration:start -->
## Experiment Calibration

This project uses the local experiment-calibration package at `./experiment-calibration/`.

For experiment-related tasks, use `./experiment-calibration/SKILL.md` as the router.

If `.experiment-calibration/state.json` exists, treat this project as initialized for experiment calibration.

Runtime data lives under `./.experiment-calibration/`.

Important runtime files:

- `./.experiment-calibration/state.json`
- `./.experiment-calibration/research_context.md`
- `./.experiment-calibration/literature_baselines.md`
- `./.experiment-calibration/experiment_rubric.md`
- `./.experiment-calibration/experiment_memo.md`
- `./.experiment-calibration/feedback.md`
- `./.experiment-calibration/change_log.md`
- `./.experiment-calibration/file_structure.md`

Route experiment tasks as follows:

- `实验初始化` / `experiment init` -> `./experiment-calibration/skills/experiment-init/SKILL.md`
- `实验状态` / `experiment status` -> `./experiment-calibration/skills/experiment-status/SKILL.md`
- `找实验想法` / `seed hypotheses` -> `./experiment-calibration/skills/experiment-seed/SKILL.md`
- `实验打分` / `score hypothesis` -> `./experiment-calibration/skills/experiment-score/SKILL.md`
- `实验前预测` / `preregister` / `predict experiment` -> `./experiment-calibration/skills/experiment-predict/SKILL.md`
- `记录实验` / `experiment run` -> `./experiment-calibration/skills/experiment-run/SKILL.md`
- `实验复盘` / `experiment retro` -> `./experiment-calibration/skills/experiment-retro/SKILL.md`
- `升级实验 rubric` / `bump experiment rubric` -> `./experiment-calibration/skills/experiment-bump/SKILL.md`

Core rules:

1. Predict before observing results.
2. Keep prediction sections immutable; append results only under retrospective sections.
3. Blind scoring may read only the target hypothesis/proposal and `./.experiment-calibration/experiment_rubric.md`.
4. Keep concrete outcomes and rubric-change evidence in `./.experiment-calibration/experiment_memo.md`, not `./.experiment-calibration/experiment_rubric.md`.
5. If a prediction contains concrete metric values, percentages, or benchmark comparisons, first run metric grounding using `./.experiment-calibration/research_context.md` and `./.experiment-calibration/literature_baselines.md`; use focused web search when the existing baseline is insufficient.
6. Rubric changes require historical replay or explicit replay-debt tracking.
7. This project is experiment-first; paper/submission workflows are not part of the MVP.
8. After experiment-calibration workflows create, edit, delete, rename, or move durable files, update `./.experiment-calibration/change_log.md`; update `./.experiment-calibration/file_structure.md` when the project tree changes.

Response provenance:

For experiment-calibration tasks, start with a compact source block:

```text
Skill matched: experiment-calibration
Active protocol: <root | experiment-init | experiment-predict | experiment-retro | ...>
Instruction source:
- CLAUDE.md
- ./experiment-calibration/SKILL.md
- ./experiment-calibration/skills/<skill>/SKILL.md
```

Meta-calibration:

When the user corrects experiment-calibration behavior or says future runs should work differently, treat that feedback as data for improving the skill itself.

1. Classify the correction as routing, root protocol, sub-skill behavior, template output, hook enforcement, state schema, or documentation.
2. Identify the file to update.
3. For low-risk local changes, update the relevant `./experiment-calibration/` file directly.
4. Record the feedback in `./.experiment-calibration/feedback.md` if present, otherwise in `./experiment-calibration/feedback.md`.
5. Add a regression prompt.

Never register/install global skills, run `install.sh`, or write to `~/.claude/skills` unless the user explicitly asks.

Change tracking:

Use `./experiment-calibration/shared-references/change-tracking.md` for the required format of `change_log.md` and `file_structure.md`. Do not let blind scoring read those tracking files.
<!-- experiment-calibration:end -->
