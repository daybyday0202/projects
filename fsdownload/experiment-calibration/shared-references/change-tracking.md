# Change Tracking

Initialized projects keep two human-readable tracking files:

```text
.experiment-calibration/change_log.md
.experiment-calibration/file_structure.md
```

Use them to make durable file edits and the current project layout easy to inspect.

## When To Update

After any experiment-calibration workflow creates, edits, deletes, renames, or moves durable files:

1. Append one entry to `.experiment-calibration/change_log.md`.
2. Update `.experiment-calibration/file_structure.md` when the file tree changed, when a new report/prediction/experiment folder was created, or when the user asks to inspect structure.
3. Update `last_change_log_at` and, when applicable, `last_structure_snapshot_at` in `.experiment-calibration/state.json` during the same state write if that workflow already writes state.

Read-only workflows such as `/experiment-status` must not update tracking files.

Blind scoring must not read tracking files. They may contain result paths, retrospective hints, or other contamination signals.

## Change Log Entry

Insert new entries at the top of `## Entries` so the newest change is first:

```markdown
## YYYY-MM-DD HH:MM TZ — <protocol>: <short purpose>

- Request: <user request or inferred workflow goal>
- Files created: <paths or none>
- Files edited: <paths or none>
- Files deleted/moved: <paths or none>
- State fields changed: <fields or none>
- Structure snapshot updated: yes/no
- Verification: <checks run or not run>
- Notes: <important caveats, failures, or follow-up>
```

Do not create a second recursive entry just because `change_log.md`, `file_structure.md`, or `state.json` was updated for tracking. Include those tracking files in the same entry when clarity helps.

## File Structure Snapshot

Keep `.experiment-calibration/file_structure.md` concise and scannable:

- Include project-root files relevant to experiment calibration.
- Include the full `.experiment-calibration/` runtime structure, excluding `cache/` contents.
- Include generated experiment/prediction/report paths.
- Exclude `.git/`, dependency folders, raw model outputs, caches, and large artifacts unless they are explicitly linked as experiment artifacts.

Prefer a tree-style code block plus a short "Notable paths" section. If a command such as `find` or `rg --files` is used to build the snapshot, mention the command in the snapshot metadata.

## Missing Tracking Files

If an older project lacks these files, create them from:

```text
experiment-calibration/templates/change_log.template.md
experiment-calibration/templates/file_structure.template.md
```

Then append a change-log entry noting that tracking was backfilled.
