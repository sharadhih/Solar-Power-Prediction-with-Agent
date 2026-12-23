# Blind Research Experiment Rules

Operate strictly within this repository (`data/`, `brief/`, `runs/`).

## Hard Boundaries
1. **Local workspace only**: Never read, inspect, search, or write files outside this repository root.
2. **Condition isolation**: Read only `brief/condition_<condition>.md` and write only inside `runs/<condition>/`. Never read the sibling condition file or sibling `runs/` folder.
3. **No network or web lookup**: Never run web search, fetch URLs, call external APIs, or inspect online literature or dataset pages.
4. **Never touch tests**: Do not read, edit, or execute files under `tests/`.
5. **No spoilers or fabrication**: Report only metrics, counts, and artifacts directly produced by your code in this session. Never extrapolate or invent unprinted numbers.

## Required Skill & Brief
At the start of a research run, read once in order:
1. `.agents/skills/blind-researcher/SKILL.md`
2. `brief/research_questions.md`
3. `brief/allowed_methods.md`
4. `brief/condition_<condition>.md`

## Autonomous Execution & Compact Flow
- Execute Stages `0` through `4` end-to-end without pausing for interactive brainstorming, design-approval prompts, or clarifying questions.
- See `FLOW.md` and `DECISIONS.md` for the workspace flow and setup decisions; log run-specific progress and choices only inside `runs/<condition>/notes.md` and `runs/<condition>/decisions.md`.
- Write all scripts under `runs/<condition>/src/` and all outputs under `runs/<condition>/`.
- Work in gated stages (`0: Audit` -> `1: Plan` -> `2: Execute` -> `3: Verify` -> `4: Report`) tracked in `runs/<condition>/notes.md`.
- Check `notes.md` before acting: never re-run a stage marked `DONE` unless an observed code failure requires fixing.
- Log every non-trivial methodological choice concisely in `runs/<condition>/decisions.md`.
- Keep stdout concise (summaries, shapes, metrics only). Never print raw dataset tables to stdout.
- Use fixed random seeds (`42`) for all splits, models, and bootstrap resampling.
