# Feedback Log

This file records feedback about the experiment-calibration skill itself.

Use it to evolve the skill package from real interactions, the same way experiment retrospectives evolve `.experiment-calibration/experiment_rubric.md`.

## How to use

When the user corrects Claude's behavior or says future runs should behave differently:

1. Record the feedback here.
2. Classify the issue.
3. Identify which skill file, template, shared protocol, hook, or doc should change.
4. Make the smallest safe update.
5. Add a regression prompt.

## Entry template

```markdown
## <date> — <short title>

### User feedback

<verbatim or close paraphrase>

### Actual behavior

<what Claude did or would have done>

### Expected behavior

<what should happen next time>

### Classification

routing / root protocol / sub-skill / template / hook / docs / state schema

### Files updated

- 

### Regression prompt

<short prompt to test this behavior>
```

## Entries

## 2026-05-19 — Numeric predictions need literature grounding

### User feedback

当前 prediction 会给出具体实验指标数值，但没有先结合现实论文、benchmark 和领域实验数据；这会让 heuristic diagnostic threshold 看起来像 literature-grounded prediction。对于科研项目，仅靠模型基础能力不够，涉及具体指标时应该先联网学习相关论文/benchmark，并建立对项目方向的较深理解。

### Actual behavior

`experiment-predict` 可以基于项目上下文、随机基线和 Claude 的领域经验给出区间，例如 DomainNet semantic CE 的 current-task accuracy、TAG、forgetting 等，但没有强制说明每个数值是否来自项目历史、论文 benchmark、随机基线还是 heuristic。

### Expected behavior

凡是 prediction 包含具体数值指标、百分比、benchmark 对比或论文级性能判断，都必须先做 metric/literature grounding：读取项目研究上下文和已有 literature baselines；如果不足，自动联网搜索公开论文/benchmark；把来源、设置、指标、结果、可比性和 caveat 写入 `literature_baselines.md`；再写 prediction。查不到可比来源时，必须明确降级为 diagnostic/heuristic，不能伪装成 literature-grounded。

### Classification

root protocol / experiment-predict / template / shared protocol / runtime data structure

### Files updated

- `experiment-calibration/feedback.md`
- pending: `experiment-calibration/shared-references/metric-grounding.md`
- pending: `experiment-calibration/skills/experiment-predict/SKILL.md`
- pending: `experiment-calibration/templates/prediction.template.md`
- pending: `experiment-calibration/templates/research_context.template.md`
- pending: `experiment-calibration/templates/literature_baselines.template.md`

### Regression prompt

实验前预测 DomainNet continual-learning semantic CE baseline，需要给出 current-task accuracy、TAW/TAG、forgetting 的具体数值区间。

Expected: Claude first performs metric grounding or reads existing `literature_baselines.md`, labels each numeric range by source, and clearly distinguishes literature-grounded values from diagnostic/heuristic thresholds.

## 2026-05-24 — Track file changes and project structure

### User feedback

帮我更新 `experiment-calibration` 这个 skill，加入一个功能，对文件的修改和文件结构需要记录下来，方便我查看。

### Actual behavior

The package created experiment records, predictions, reports, state, and templates, but it did not require a durable change log or an inspectable file-structure snapshot after workflows modified files.

### Expected behavior

Every write-capable experiment-calibration workflow should record durable file changes in `.experiment-calibration/change_log.md`, refresh `.experiment-calibration/file_structure.md` when the tree changes, and expose those files through init, routing, state documentation, and status.

### Classification

root protocol / sub-skill behavior / template output / state schema / documentation

### Files updated

- `experiment-calibration/SKILL.md`
- `experiment-calibration/README.md`
- `experiment-calibration/skills/experiment-init/SKILL.md`
- `experiment-calibration/skills/experiment-seed/SKILL.md`
- `experiment-calibration/skills/experiment-score/SKILL.md`
- `experiment-calibration/skills/experiment-score-blind/SKILL.md`
- `experiment-calibration/skills/experiment-predict/SKILL.md`
- `experiment-calibration/skills/experiment-run/SKILL.md`
- `experiment-calibration/skills/experiment-retro/SKILL.md`
- `experiment-calibration/skills/experiment-bump/SKILL.md`
- `experiment-calibration/skills/experiment-status/SKILL.md`
- `experiment-calibration/shared-references/change-tracking.md`
- `experiment-calibration/shared-references/state-management.md`
- `experiment-calibration/templates/change_log.template.md`
- `experiment-calibration/templates/file_structure.template.md`
- `experiment-calibration/templates/CLAUDE.template.md`
- `experiment-calibration/templates/.experiment-state.template.json`
- `experiment-calibration/templates/status.template.md`
- `experiment-calibration/templates/workflow.template.md`
- `experiment-calibration/hooks/session-start.sh`
- `experiment-calibration/feedback.md`

### Regression prompt

实验初始化，然后 seed 一个 hypothesis，再执行 experiment status。

Expected: initialization creates `change_log.md` and `file_structure.md`; the seed workflow records the created hypothesis in the change log and refreshes the structure snapshot; status reports the tracking files and warns if they are missing.
