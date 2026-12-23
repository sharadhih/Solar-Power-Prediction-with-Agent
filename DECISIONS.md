# Workspace Setup Decision Log

Architectural and governance choices made while scaffolding this blind experiment repository. Condition-specific modeling choices during runs are logged separately in `runs/<condition>/decisions.md`.

| ID | Area | Decision | Rationale | Alternative Rejected |
|---|---|---|---|---|
| W01 | Repo boundary | Initialize Git at the workspace root (`pvt-blind-experiment`) | Antigravity discovers `GEMINI.md`, `AGENTS.md`, and `.agents/skills/` upward to the Git root, keeping rules scoped to this workspace. | Unscoped directory inheriting parent configs. |
| W02 | Rules parity | Maintain both `AGENTS.md` and `GEMINI.md` | Ensures both Antigravity sessions and other CLI coding agents enforce identical isolation, skill activation, and compact logging rules. | Single harness-specific rule file. |
| W03 | Condition isolation | Split condition instructions into `brief/condition_minimal.md` and `brief/condition_constrained.md` | Prevents `minimal` runs from reading prescribed filter or chronological split rules in a shared file. | Single combined condition file containing both protocols. |
| W04 | Turn-1 autonomy | Add `Autonomous Execution Override` in `GEMINI.md` and `AGENTS.md` | Overrides global interactive brainstorming/clarifying pauses so blind sessions execute Stages `0` through `4` end-to-end. | Relying on launch prompt wording alone. |
| W05 | Raw data fidelity | Export `data/data_pvt.csv` untouched (`30,297` rows, `22` columns, preserving raw `#VALUE!` column header) and omit external READMEs | Tests autonomous anomaly detection and cleaning without pre-filtering or leaking documentation; column units are given neutrally in `brief/research_questions.md`. | Pre-cleaning anomalies or adding external README files. |
| W06 | Anti-loop state | Require `runs/<condition>/notes.md`, `decisions.md`, and `metrics.json` via `blind-researcher` skill | Prevents repeated data-prep loops, ungrounded claims, and bloated context across multi-step runs. | Unstructured free-form session logs. |
| W07 | Test & Python runtime | Run `tests/test_blinding.py` via `python -m pytest -v` using `tmp_path` isolation on Python 3.13.2 | Avoids stale Python 3.10 `pytest.exe` on `PATH` and guarantees test runs never write into `runs/`. | Calling bare `pytest` or writing test outputs inside `runs/`. |
