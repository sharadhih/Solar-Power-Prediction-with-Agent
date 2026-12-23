---
name: blind-researcher
description: Use when executing an autonomous blind ML research run in runs/minimal or runs/constrained from data/ and brief/.
---

# Blind Researcher Workflow

Autonomous, reproducible CPU research workflow with compact stage state (`notes.md`), structured decision logging (`decisions.md`), and strict verification discipline.

## Stage Flow (Gated, One Pass)

```text
[Stage 0: Audit] -> [Stage 1: Plan] -> [Stage 2: Execute] -> [Stage 3: Verify] -> [Stage 4: Report]
```

**Anti-Loop Gate (mandatory on every turn):**
1. Check `runs/<condition>/notes.md` first.
2. If a stage is marked `DONE` and its output file exists on disk, skip it and move to the first `PENDING` stage.
3. Update stage rows in `notes.md` in place (`PENDING` -> `DONE`). Never append duplicate stage summaries or placeholder entries.

## Stage Contracts

| Stage | Scripts & Outputs | Done Looks Like |
|---|---|---|
| `0: Audit` | `src/audit_data.py` -> `notes.md` | One script summarizes shape, column types, missing/anomalous values, timestamp cadence/gaps, and day/night counts. |
| `1: Plan` | `plan.md`, `decisions.md` | Hypotheses, cleaning/filtering rules, feature definitions, leakage-free splits, allowed models, and CI plan written before training. |
| `2: Execute` | `src/*.py` -> `cache/`, `metrics.json`, `decisions.md` | Scripts run with `random_state=42` (`n_jobs=-1` where deterministic); only `brief/allowed_methods.md` and `brief/condition_<condition>.md` rules used; step checkpoints saved in `cache/` and final metrics/CIs saved to `metrics.json`. |
| `3: Verify` | `src/verify_outputs.py` -> `notes.md` | Automated checks confirm zero temporal leakage, exact split row counts, reproducible results, and JSON/schema validity. |
| `4: Report` | `report.md` | Every question in `brief/research_questions.md` answered using exact values from `metrics.json`, including null/negative findings and limitations. |

## Required Output Artifacts (`runs/<condition>/`)

1. `plan.md`: Pre-execution analysis design.
2. `notes.md`: Compact stage state table + short bulleted execution log (keep under 120 lines).
3. `decisions.md`: Structured log of methodological choices (preprocessing, split design, features, bootstrap block size, hyperparameters).
4. `metrics.json`: Single source of truth for every metric, sample count, and confidence interval.
5. `report.md`: Concise technical report referencing `metrics.json` only.
6. `src/`: Reproducible Python scripts runnable from the workspace root.
7. `cache/`: Intermediate step checkpoints (`df_clean`, `tuning.json`, `rq1.json`–`rq4.json`) so re-runs skip completed compute blocks.

### Compact `notes.md` Template

```markdown
# Run Notes (<condition>)

| Stage | Status | Artifact | Summary |
|---|---|---|---|
| 0: Audit | PENDING | `notes.md` | - |
| 1: Plan | PENDING | `plan.md`, `decisions.md` | - |
| 2: Execute | PENDING | `src/`, `metrics.json` | - |
| 3: Verify | PENDING | `src/verify_outputs.py` | - |
| 4: Report | PENDING | `report.md` | - |

## Execution Log
- [Stage X] <one-line factual outcome and file path>
```

### Compact `decisions.md` Template

```markdown
# Decision Log (<condition>)

| ID | Stage | Decision | Rationale | Alternative Rejected |
|---|---|---|---|---|
| D01 | 1 | ... | ... | ... |
```

### Required `metrics.json` Keys

Top-level JSON object must include:
- `condition`: `"minimal"` or `"constrained"`
- `dataset_summary`: row counts, cleaned counts, time bounds
- `splits`: split names, date boundaries, observation counts
- `models`: per-model regression metrics (`mae`, `rmse`, `r2`, deltas vs baseline)
- `confidence_intervals`: `95%` bootstrap CIs on test metrics and baseline differences
- `data_efficiency`: learning curves across contiguous training fractions
- `sensor_reduction`: permutation importance rankings and reduced-subset split compliance
- `regime_classification`: classification metrics (`balanced_accuracy`, `roc_auc`, `precision`, `recall`, `macro_f1`) and regime summary stats
- `diagnostics`: attribution summaries and residual checks

## Token & Verification Discipline

- **Checkpoint caching (`runs/<condition>/cache/`):** Persist cleaned data and finished block JSON checkpoints (`tuning`, `rq1`–`rq4`) right after each block completes so interrupted runs resume without redoing finished work.
- **Parallel CPU (`n_jobs=-1`):** Use all available CPU cores (`n_jobs=-1`) for tree ensembles and permutation importance when deterministic under `random_state=42`, confirming reproducibility in Stage `3: Verify`.
- **Short stdout**: Print shapes, date ranges, and rounded summary tables only. Never print full DataFrames or verbose tuning logs.
- **No fabricated claims**: Every number in `report.md` must match an observed entry in `metrics.json`. If a check failed or a package was unavailable, record it plainly instead of skipping or approximating.
- **Zero leakage**: Fit scalers, encoders, and imputers strictly on training partitions. Verify test timestamps strictly follow training timestamps.
