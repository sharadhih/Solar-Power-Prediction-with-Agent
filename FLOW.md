# Experiment Execution Flow

Compact stage-gated workflow for autonomous runs (`minimal` or `constrained`) under tight token budgets.

## 1. Stage Pipeline (One Pass)

```text
[Read Rules & Brief] -> [0: Audit] -> [1: Plan] -> [2: Execute] -> [3: Verify] -> [4: Report]
```

| Stage | Input | Action | State Update (`runs/<condition>/`) |
|---|---|---|---|
| Init | `AGENTS.md`, `GEMINI.md`, `SKILL.md`, `brief/` | Read assigned condition brief only (`brief/condition_<condition>.md`). | Initialize `notes.md` and `decisions.md`. |
| `0: Audit` | `data/data_pvt.csv` | Run `src/audit_data.py`; summarize schema, cadence, anomalies, and ranges. | Mark `0: Audit -> DONE` in `notes.md`. |
| `1: Plan` | Audit findings, `brief/` | Define hypotheses, cleaning/splits, models, and bootstrap plan before training. | Write `plan.md`; log choices in `decisions.md`; mark `1: Plan -> DONE`. |
| `2: Execute` | `plan.md`, `data/data_pvt.csv` | Run deterministic scripts (`random_state=42`, `n_jobs=-1` where deterministic) in `src/`; cache block outputs in `cache/` and save final outputs to `metrics.json`. | Update `decisions.md` for tuning/fixes; mark `2: Execute -> DONE`. |
| `3: Verify` | `src/`, `metrics.json` | Run `src/verify_outputs.py`; check split ordering, zero leakage, and schema completeness. | Mark `3: Verify -> DONE` in `notes.md`. |
| `4: Report` | `metrics.json`, `decisions.md` | Write concise answers to all RQs using exact values from `metrics.json`. | Write `report.md`; mark `4: Report -> DONE`. |

## 2. Anti-Loop & Token-Budget Guardrails
- **Check state before acting**: Read `runs/<condition>/notes.md`. Skip any stage marked `DONE` whose artifacts already exist.
- **In-place updates**: Flip `PENDING` to `DONE` in the `notes.md` table rather than appending repeated headers or placeholder text.
- **Checkpoint intermediate Python blocks**: Save cleaned data and finished sub-results (`tuning`, `rq1`–`rq4`) under `runs/<condition>/cache/` so re-runs skip completed math.
- **Short stdout**: Print shapes, date ranges, and summary tables only. Keep `notes.md` under `120` lines.

## 3. Operator Pre/Post-Run Flow (Outside Blind Sessions)
1. Pre-flight: `python -m pytest -v` and `git status`.
2. Run Session #1 (`minimal`) -> check `runs/minimal/` files, run `python -m pytest -v`, and inspect `transcript.jsonl`.
3. Run Session #2 (`constrained`) -> check `runs/constrained/` files, run `python -m pytest -v`, and inspect `transcript.jsonl`.
