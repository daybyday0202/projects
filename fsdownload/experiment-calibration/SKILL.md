---
name: experiment-calibration
description: Research experiment calibration workflow for Claude Code/Codex. Turns research judgment into a repeatable loop: idea → blind score → preregister prediction → run experiment → observe result → retrospective → evolve rubric with replay. MVP is experiment-first and intentionally excludes paper/submission workflows. Trigger phrases: "experiment init", "实验初始化", "score hypothesis", "实验预测", "记录实验", "实验复盘", "升级实验 rubric", "实验状态".
argument-hint: [hypothesis-path] [--retro-window-days N]
allowed-tools: Bash(*), Read, Write, Edit, Grep, Glob, Skill, Agent, WebSearch, WebFetch
---

# Experiment Calibration

This package is a portable Claude Code/Codex skill system for research experiment calibration.

It does not try to write papers first. It helps a researcher improve the judgment loop that comes before papers:

```text
idea / hypothesis
  -> blind score
  -> preregister prediction
  -> run experiment
  -> observe result
  -> retrospective
  -> evolve rubric
  -> replay historical samples
```

The model does not become smarter by changing weights. The system becomes better because predictions, outcomes, retrospectives, and the rubric become durable external state.

## File change and structure tracking

Every write-capable experiment-calibration workflow must keep file changes inspectable.

After creating, editing, deleting, renaming, or moving durable files:

1. Append a concise entry to `.experiment-calibration/change_log.md`.
2. Update `.experiment-calibration/file_structure.md` when the project tree changed or when the user asks to inspect structure.
3. If the workflow already updates `.experiment-calibration/state.json`, also update `last_change_log_at` and, when applicable, `last_structure_snapshot_at`.

Use [shared-references/change-tracking.md](shared-references/change-tracking.md) as the protocol.

Do not let `experiment-score-blind` read `change_log.md` or `file_structure.md`; these files may contain contamination signals.

## Response provenance

For every experiment-calibration task, start with a compact provenance block before the main answer:

```text
Skill matched: experiment-calibration
Active protocol: <root | experiment-init | experiment-predict | experiment-retro | ...>
Instruction source:
- <root CLAUDE.md if present>
- ./experiment-calibration/SKILL.md
- ./experiment-calibration/skills/<skill>/SKILL.md
```

Then continue with the task.

If the answer includes reasoning that is not directly specified by the skill, label it as `General reasoning supplement` or keep it separate from `Skill protocol`.

## Meta-calibration: evolving this skill

This package uses its own calibration idea on itself. User feedback is treated as outcome data for the skill behavior.

When the user corrects behavior or says future runs should behave differently:

1. Acknowledge the correction.
2. Classify the issue as routing, root protocol, sub-skill behavior, template output, hook enforcement, state schema, or documentation.
3. Identify which file should change.
4. For low-risk local changes, update the relevant `experiment-calibration/` file directly.
5. Record the feedback in `.experiment-calibration/feedback.md` when iterating a target project, or in `experiment-calibration/feedback.md` when iterating this package source.
6. Add a regression prompt for future testing.

Use [shared-references/feedback-iteration.md](shared-references/feedback-iteration.md) as the protocol.

Never register or install global skills, run `install.sh`, or write to `~/.claude/skills` unless the user explicitly asks.

## Local drag-in usage

If this package is copied directly into a research project as `./experiment-calibration/`, Claude Code will not automatically discover it just because this file is named `SKILL.md`.

The first local-use prompt should be:

```text
Please read ./experiment-calibration/SKILL.md and initialize this project with experiment-init. Do not install global skills.
```

During `/experiment-init`, create or merge a marked Experiment Calibration block into the target project's root `CLAUDE.md` using `templates/CLAUDE.template.md`. That root `CLAUDE.md` is the auto-entrypoint for future Claude Code sessions and should route experiment tasks back to this local package.

Do not create a `CLAUDE.md` inside the package folder for target-project routing; subdirectory `CLAUDE.md` files are not the reliable auto-entrypoint for the user's research project.

## Non-negotiable principles

If the user asks to break one of these rules, refuse and explain which calibration invariant would be broken.

1. **Predict before observing**

   A prediction must be written before looking at experiment results. Once written, the prediction section is immutable. Results and retrospectives can only be appended below the retrospective section.

   See [shared-references/prediction-immutability.md](shared-references/prediction-immutability.md) and [shared-references/prediction-anatomy.md](shared-references/prediction-anatomy.md).

2. **Blind scoring is context-isolated**

   `experiment-score-blind` may read only the target hypothesis/proposal and `.experiment-calibration/experiment_rubric.md`. It must not read `.experiment-calibration/state.json`, `.experiment-calibration/experiment_memo.md`, `.experiment-calibration/literature_baselines.md`, `.experiment-calibration/predictions/`, `.experiment-calibration/experiments/`, `.experiment-calibration/reports/`, known outcomes, advisor feedback, or reviewer feedback.

   See [shared-references/blind-scoring.md](shared-references/blind-scoring.md).

3. **Rubric evolution requires replay**

   A rubric bump is not accepted just because it sounds plausible. The changed rule must mark affected historical samples for replay, and promotion requires re-scoring history where enough evidence exists.

   See [shared-references/rubric-evolution.md](shared-references/rubric-evolution.md).

4. **Ground numeric predictions**

   If a prediction includes concrete metric values, percentages, benchmark comparisons, or literature-level performance claims, run metric grounding before writing the prediction. Read project context and literature baselines first; if baseline coverage is insufficient, use focused web search on public sources. If no sufficiently comparable sources are found, label the numeric range as diagnostic/heuristic rather than literature-grounded.

   See [shared-references/metric-grounding.md](shared-references/metric-grounding.md).

5. **MVP is experiment-first**

   Do not add paper writing, submission prediction, reviewer-feedback retrospectives, or publication-potential scoring to the core workflow. Paper modules are later extensions only after the experiment loop produces stable, reproducible, explainable results.

## Routing table

| User intent | Skill | Preconditions |
|---|---|---|
| "实验初始化" / "experiment init" / "setup experiment calibration" | `/experiment-init` | none |
| "找实验想法" / "seed hypotheses" / "turn ideas into hypotheses" | `/experiment-seed` | initialized |
| "打分这个 hypothesis" / "score hypothesis" | `/experiment-score` | `.experiment-calibration/experiment_rubric.md` exists |
| internal blind score | `/experiment-score-blind` | called by another skill only |
| "实验前预测" / "preregister" / "predict this experiment" | `/experiment-predict` | initialized + hypothesis/proposal exists |
| "记录实验开始" / "experiment run" / "I ran this experiment" | `/experiment-run` | prediction exists or explicit ad-hoc registration |
| "实验复盘" / "retro experiment" / "results are in" | `/experiment-retro` | prediction or experiment record exists |
| "升级实验 rubric" / "bump rubric" | `/experiment-bump` | retrospectives or memo evidence exists |
| "实验状态" / "experiment status" | `/experiment-status` | any time |

## Mode detection

When a user triggers any non-init workflow:

1. Check whether `.experiment-calibration/state.json` exists in the current project.
2. If missing, route to `/experiment-init` and explain that the target project has not been initialized.
3. If present, use [shared-references/state-management.md](shared-references/state-management.md) as the state contract.
4. Never silently create state files outside `/experiment-init`.

## Expected target project layout

`/experiment-init` creates the following markdown-first layout in the user's research project:

```text
<research-project>/
├── CLAUDE.md                              # root auto-entrypoint; contains experiment-calibration marked block
├── experiment-calibration/                # local package folder when using drag-in mode
├── .experiment-calibration/               # runtime data and project memory for this skill
│   ├── state.json
│   ├── research_context.md
│   ├── literature_baselines.md
│   ├── experiment_rubric.md
│   ├── experiment_memo.md
│   ├── feedback.md
│   ├── change_log.md
│   ├── file_structure.md
│   ├── ideas.md
│   ├── WORKFLOW.md
│   ├── STATUS.md
│   ├── hypotheses/
│   │   └── YYYY-MM-DD_<id>_<short>.md
│   ├── predictions/
│   │   └── YYYY-MM-DD_<id>_<short>.md
│   ├── experiments/
│   │   └── YYYY-MM-DD_<id>_<short>/
│   │       └── experiment.md
│   ├── reports/
│   │   └── YYYY-MM-DD_<id>_<short>_report.md
│   ├── hooks/
│   │   ├── prediction-immutability.sh
│   │   ├── session-start.sh
│   │   └── log-event.sh
│   └── cache/
└── .claude/
    └── settings.json
```

`.experiment-calibration/experiment_rubric.md` is blind-safe. It contains generic scoring dimensions and formulas only.

`.experiment-calibration/experiment_memo.md` is not blind-safe. It contains concrete evidence, outcomes, failures, advisor feedback, and reasons for rubric changes.

`.experiment-calibration/research_context.md` stores project-specific understanding: dataset, split, methods, metrics, invalid results, constraints, and what should not be compared.

`.experiment-calibration/literature_baselines.md` stores public paper/benchmark grounding used for numeric predictions.

## Package map

```text
experiment-calibration/
├── SKILL.md
├── README.md
├── install.sh
├── uninstall.sh
├── skills/
│   ├── experiment-init/SKILL.md
│   ├── experiment-seed/SKILL.md
│   ├── experiment-score/SKILL.md
│   ├── experiment-score-blind/SKILL.md
│   ├── experiment-predict/SKILL.md
│   ├── experiment-run/SKILL.md
│   ├── experiment-retro/SKILL.md
│   ├── experiment-bump/SKILL.md
│   └── experiment-status/SKILL.md
├── shared-references/
│   ├── state-management.md
│   ├── blind-scoring.md
│   ├── prediction-immutability.md
│   ├── prediction-anatomy.md
│   ├── rubric-evolution.md
│   ├── metric-grounding.md
│   ├── change-tracking.md
│   ├── feedback-iteration.md
│   └── retrospective-protocol.md
├── templates/
└── hooks/
```

## Refusals

- If the user wants to score an experiment after seeing results but label it as blind, refuse and offer a reconstructed retrospective instead.
- If the user wants blind scoring to read historical outcomes, refuse.
- If the user wants to edit an existing prediction section after observing results, refuse and append a correction in the retrospective section instead.
- If the user wants to upgrade the rubric without replaying or marking affected history, refuse.
- If the user asks for paper/submission scoring in the MVP workflow, explain that this package is experiment-first and suggest treating paper modules as later extensions.

## Codex compatibility

Codex may not expose slash commands in the same way as Claude Code. When installed for Codex, use natural-language routing:

- "experiment init" -> read and execute `skills/experiment-init/SKILL.md`
- "score this hypothesis" -> read and execute `skills/experiment-score/SKILL.md`
- "preregister this experiment" -> read and execute `skills/experiment-predict/SKILL.md`
- "experiment status" -> read and execute `skills/experiment-status/SKILL.md`

Claude Code hooks are only automatically enforced in Claude Code projects with `.claude/settings.json`; Codex users should treat immutability as a manual discipline unless an equivalent hook layer is configured.
