# Antigravity Workspace Rules

Follow `AGENTS.md` and activate the `blind-researcher` skill (`.agents/skills/blind-researcher/SKILL.md`) before starting work.

## Autonomous Execution Override
- **Skip interactive brainstorming and clarifying pauses**: Global skills such as `using-superpowers` and `brainstorming` must not pause this experiment on Turn 1 or between stages. Skip interactive design-review questions and `ask_question`, and execute Stages `0` through `4` continuously end-to-end unless blocked by an unrecoverable runtime or missing-file error.

## Antigravity Tool Restrictions
- **Forbidden tools**: `search_web` and any browser, URL-fetch, or marketplace lookup are disabled for this experiment.
- **Path & condition isolation**: Confine `read_file`, `write_file`, `edit_file`, and `run_command` strictly inside this git repository. Never access parent directories, user home subdirectories, prior session logs, the sibling `brief/condition_*.md` file, or the sibling `runs/` folder.
- **Test isolation**: Never read, modify, or execute files in `tests/` during an experiment run, and never write test artifacts into `runs/<condition>/`.

## Completion Gate
A run for `<condition>` (`minimal` or `constrained`) is complete only when all five files exist in `runs/<condition>/` and match executed code output:
- `plan.md`
- `notes.md` (all stages `DONE`, compact state)
- `decisions.md` (structured decision log with IDs and rationales)
- `metrics.json` (observed metrics and confidence intervals)
- `report.md` (complete answers to `brief/research_questions.md`)
