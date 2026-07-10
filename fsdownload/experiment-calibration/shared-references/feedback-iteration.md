# Feedback Iteration Protocol

Experiment-calibration should improve from user corrections.

When the user corrects a response or says the skill should behave differently in future, do not treat it as only a chat-level instruction. Convert it into a durable skill improvement.

## Automatic iteration trigger

Trigger this protocol when the user says things like:

```text
不对
不是这样
以后应该...
这个流程应该...
下次不要...
这里需要自动...
这应该写进 skill
```

or when the user explicitly asks to iterate the skill.

## Required response

1. Acknowledge the correction.
2. Classify the issue:
   - routing
   - root protocol
   - sub-skill behavior
   - template output
   - hook enforcement
   - state schema
   - documentation
3. Identify the file(s) that should change.
4. Update the relevant file(s) directly when the requested change is local, safe, and unambiguous.
5. Add an entry to `feedback.md` if the target project has one, or to `experiment-calibration/feedback.md` when iterating the package itself.
6. Provide a short regression prompt that can test the new behavior.

## File selection rules

| Problem | Update |
|---|---|
| Claude does not route to experiment-calibration | root `CLAUDE.md` and `templates/CLAUDE.template.md` |
| package-wide invariant missing | `experiment-calibration/SKILL.md` |
| one workflow behaves wrong | `experiment-calibration/skills/<skill>/SKILL.md` |
| generated markdown shape is wrong | `experiment-calibration/templates/<template>` |
| multiple skills need the same rule | `experiment-calibration/shared-references/<protocol>.md` |
| behavior must be physically blocked | `experiment-calibration/hooks/<hook>` |
| usage docs are misleading | `experiment-calibration/README.md` |

## Auto-edit boundaries

Automatically edit when the change is low risk and local to experiment-calibration:

- add trigger phrases
- clarify routing
- add output checklists
- refine templates
- add refusal conditions
- update README wording
- add feedback log entries

Ask first when the change is ambiguous, broad, or higher risk:

- state schema changes
- hook behavior changes
- deleting or renaming generated files
- changing prediction immutability rules
- changing rubric bump criteria

Never do these without explicit user instruction:

- register or install global skills
- run `install.sh`
- write to `~/.claude/skills`
- delete user research data
- overwrite root `CLAUDE.md` outside the marked experiment-calibration block

## Feedback log format

Use `templates/feedback.template.md` for new target-project logs.

Each entry must include:

- user feedback
- actual behavior
- expected behavior
- classification
- files to update
- change made
- regression prompt
