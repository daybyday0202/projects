# State Management

`.experiment-calibration/state.json` is the single shared runtime state file for an initialized research project.

It belongs in the user's research project under `.experiment-calibration/`, not in the skill package and not in `~/.claude/`.

## Location

```text
<research-project>/.experiment-calibration/state.json
```

## Runtime directory

All experiment-calibration runtime data belongs under:

```text
<research-project>/.experiment-calibration/
```

The only project-root file created or merged by the skill is `CLAUDE.md`, because Claude Code uses it as the auto-entrypoint for future sessions.

## Schema v1.0

```json
{
  "schema_version": "1.0",
  "skill_version": "1.0.0",
  "rubric_version": "v0",
  "research_area": null,
  "experiment_unit": null,
  "retro_window_days": 7,
  "data_layer": "markdown",
  "runtime_dir": ".experiment-calibration",
  "hooks_installed": false,
  "calibration_samples": 0,
  "calibration_samples_at_last_bump": 0,
  "active_predictions": [],
  "active_experiments": [],
  "pending_retros": [],
  "rubric_replay_debt": [],
  "last_prediction_at": null,
  "last_metric_grounding_at": null,
  "last_experiment_run_at": null,
  "last_retro_at": null,
  "last_bump_at": null,
  "last_change_log_at": null,
  "last_structure_snapshot_at": null,
  "initialized_at": "2026-05-16T12:00:00+08:00"
}
```

## Field responsibilities

| Field | Writer | Reader | Meaning |
|---|---|---|---|
| `schema_version` | experiment-init | all skills | state schema version |
| `skill_version` | experiment-init | all skills | package version at init |
| `rubric_version` | experiment-init / experiment-bump | score / predict / bump / status | active rubric version |
| `research_area` | experiment-init | seed / predict / status | short project domain |
| `experiment_unit` | experiment-init | seed / predict / run | default unit of experiment |
| `retro_window_days` | experiment-init | predict / status / hooks | default result wait window |
| `runtime_dir` | experiment-init | all skills | runtime data directory; default `.experiment-calibration` |
| `hooks_installed` | experiment-init | status / hooks | whether hook install succeeded |
| `calibration_samples` | experiment-retro | status / bump | count of true preregistered retrospectives |
| `active_predictions` | experiment-predict / experiment-retro | status | predictions awaiting run/result |
| `active_experiments` | experiment-run / experiment-retro | status | experiments in progress |
| `pending_retros` | experiment-predict / experiment-retro | status / hooks | predictions awaiting retrospective |
| `rubric_replay_debt` | experiment-retro / experiment-bump | status / bump | history that must be replayed under a changed rubric |
| `last_metric_grounding_at` | experiment-predict | status / predict | last time web/literature metric grounding updated baselines |
| `last_change_log_at` | write-capable workflows | status | last time `.experiment-calibration/change_log.md` was updated |
| `last_structure_snapshot_at` | write-capable workflows when tree changes | status | last time `.experiment-calibration/file_structure.md` was updated |

## Runtime file map

```text
.experiment-calibration/state.json
.experiment-calibration/research_context.md
.experiment-calibration/literature_baselines.md
.experiment-calibration/experiment_rubric.md
.experiment-calibration/experiment_memo.md
.experiment-calibration/feedback.md
.experiment-calibration/change_log.md
.experiment-calibration/file_structure.md
.experiment-calibration/ideas.md
.experiment-calibration/WORKFLOW.md
.experiment-calibration/STATUS.md
.experiment-calibration/hypotheses/
.experiment-calibration/predictions/
.experiment-calibration/experiments/
.experiment-calibration/reports/
.experiment-calibration/hooks/
.experiment-calibration/cache/
```

## Read protocol

- If `.experiment-calibration/state.json` is missing, route to `/experiment-init`.
- If JSON parsing fails, report corruption and ask the user whether to repair from backup or reinitialize.
- If schema is unknown, warn and continue only when fields can be read safely.
- Use defaults for missing optional fields, but do not silently rewrite state in read-only skills.

## Write protocol

Use read-modify-write:

1. Read current state.
2. Mutate only fields owned by the current skill.
3. Write formatted JSON with two-space indentation.
4. Preserve non-ASCII characters.
5. Prefer atomic write through a temporary file when using scripts.

Pseudocode:

```python
import json, os

path = ".experiment-calibration/state.json"
tmp = path + ".tmp"
with open(path, encoding="utf-8") as f:
    state = json.load(f)
state["last_retro_at"] = now_iso
with open(tmp, "w", encoding="utf-8") as f:
    json.dump(state, f, indent=2, ensure_ascii=False)
os.replace(tmp, path)
```

## Git expectations

Commit these files if the research project itself is versioned:

```text
CLAUDE.md
experiment-calibration/
.experiment-calibration/state.json
.experiment-calibration/research_context.md
.experiment-calibration/literature_baselines.md
.experiment-calibration/experiment_rubric.md
.experiment-calibration/experiment_memo.md
.experiment-calibration/feedback.md
.experiment-calibration/change_log.md
.experiment-calibration/file_structure.md
.experiment-calibration/ideas.md
.experiment-calibration/hypotheses/
.experiment-calibration/predictions/
.experiment-calibration/experiments/
.experiment-calibration/reports/
.experiment-calibration/WORKFLOW.md
.experiment-calibration/STATUS.md
```

Do not commit local caches or secrets:

```text
.experiment-calibration/cache/
.experiment-calibration/secrets.json
```

## Invariants

- Only `/experiment-retro` increments `calibration_samples`.
- Only `/experiment-bump` promotes `rubric_version` after replay or explicit replay-debt recording.
- `/experiment-status` is read-only.
- Blind scoring must not read this state file.
- Blind scoring must not read `.experiment-calibration/change_log.md` or `.experiment-calibration/file_structure.md`.
- Runtime data must not be written into the `experiment-calibration/` skill package folder.
