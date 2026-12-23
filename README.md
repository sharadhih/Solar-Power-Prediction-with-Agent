# Blind PV/T ML Research Experiment

This repository runs an isolated, blind AI research benchmark on 1-minute solar photovoltaic-thermal (PV/T) and conventional PV monitoring data (`30,297` rows across `22` calendar days). An autonomous coding agent receives only the raw CSV dataset, four research questions, and a list of allowed classical machine learning methods, then plans, implements, verifies, and reports the full study on your local CPU without step-by-step instructions.

---

## How the Architecture Works

Two components divide the work so large datasets stay off the LLM token budget:

| Component | Where it runs | What it sees | What it produces |
| :--- | :--- | :--- | :--- |
| **LLM Agent (Antigravity)** | Cloud LLM servers | Workspace rules, briefs, Python code, and 15-to-30-line stdout summaries | Analysis plans, Python scripts (`src/`), decision logs, and `report.md` |
| **Python Runtime** | Your local laptop CPU | All `30,297` raw rows in RAM (`data/data_pvt.csv`) | Cleaned features, trained models, bootstrap CIs, and `metrics.json` |

Zero raw dataset rows enter the LLM prompt.

---

## Repository Structure

| Path | Purpose |
| :--- | :--- |
| [GEMINI.md](GEMINI.md) | Antigravity workspace rules: blocks `search_web` and URL fetches, locks file access inside this repository, enforces condition isolation, and overrides interactive pauses so Stages `0` through `4` run end-to-end. |
| [AGENTS.md](AGENTS.md) | Cross-agent rules defining the required reading order, `random_state=42`, stage gates, and concise logging. |
| [FLOW.md](FLOW.md) | Visual stage pipeline (`Audit -> Plan -> Execute -> Verify -> Report`) plus operator pre/post-run checklist. |
| [DECISIONS.md](DECISIONS.md) | Repository setup decision log (`W01` through `W07`) recording why each architectural guardrail exists. |
| [.agents/skills/blind-researcher/SKILL.md](.agents/skills/blind-researcher/SKILL.md) | Workspace skill enforcing the anti-loop gate (`notes.md`), output artifact templates, required `metrics.json` keys, and zero-leakage rules. |
| [data/data_pvt.csv](data/data_pvt.csv) | Untouched raw 1-minute monitoring log (`30,297` rows by `22` columns spanning `22` calendar days). |
| [brief/research_questions.md](brief/research_questions.md) | Dataset column definitions, target formulas (`PPVT`, `PPV`), and research questions `RQ1` through `RQ4`. |
| [brief/allowed_methods.md](brief/allowed_methods.md) | Allowed models (persistence baseline, Ridge, Logistic Regression, Random Forest, XGBoost), interpretability tools (`permutation_importance`, `partial_dependence`, `shap`), bootstrap rules, and banned methods (deep learning, AutoML, random CV splits). |
| [brief/condition_minimal.md](brief/condition_minimal.md) | Instructions for Condition 1 (`minimal`). |
| [brief/condition_constrained.md](brief/condition_constrained.md) | Instructions for Condition 2 (`constrained`). |
| `runs/minimal/` & `runs/constrained/` | Isolated output folders where each session writes `plan.md`, `notes.md`, `decisions.md`, `metrics.json`, `report.md`, `cache/`, and `src/`. |
| [tests/test_blinding.py](tests/test_blinding.py) | Automated `pytest` guard verifying raw CSV integrity, zero leak keywords, condition isolation, and `tmp_path` test safety. |

---

## Experimental Conditions (`minimal` vs `constrained`)

- **Condition 1 (`minimal`):** Gives the agent full freedom to design data cleaning, anomaly handling, observation filtering, feature engineering, chronological train/validation/test boundaries, and bootstrap block sizing. One invariant applies: training timestamps must precede validation and test timestamps, with preprocessing fitted on training partitions only.
- **Condition 2 (`constrained`):** Uses the same dataset, research questions, and allowed methods, and locks in the prescribed daytime irradiance filter, canonical train/validation/test calendar windows, multi-split rolling evaluation protocol, and sensor-reduction acceptance threshold defined in [brief/condition_constrained.md](brief/condition_constrained.md).

Comparing `minimal` against `constrained` and your completed study separates what an AI agent discovers on its own from how closely it reproduces your benchmarks under fixed rules.

---

## 5-Stage Autonomous Workflow (Inside Each Run)

Every experiment run progresses once through five gated stages tracked inside `runs/<condition>/notes.md`:

1. **`0: Audit` (`src/audit_data.py`):** Checks timestamp cadence, missing or anomalous values, physical power consistency, day/night row counts, and autocorrelation structure.
2. **`1: Plan` (`plan.md`, `decisions.md`):** States hypotheses for `RQ1` through `RQ4`, cleaning rules, feature sets, chronological splits, model grids, and bootstrap parameters before any training runs.
3. **`2: Execute` (`src/*.py` -> `cache/`, `metrics.json`):** Tunes models on validation, uses multi-core CPU parallelism (`n_jobs=-1` where deterministic) and `random_state=42`, caches completed step outputs in `cache/`, runs `1,000`-resample paired block bootstraps, tests calibration data efficiency (`5%` to `100%`), evaluates sensor subsets, and computes SHAP, PDP/ICE, and residual diagnostics.
4. **`3: Verify` (`src/verify_outputs.py`):** Confirms all required files exist, `metrics.json` has zero `NaN` or `Inf` values, split row counts and temporal boundaries hold with zero leakage, confidence intervals are valid, and held-out models reproduce stored metrics bit-for-bit.
5. **`4: Report` (`report.md`):** Answers `RQ1` through `RQ4` directly from verified values in `metrics.json`, noting negative findings and limitations.

---

## Prerequisites

Install Python `3.13+` with the CPU scientific stack (`pandas`, `numpy`, `scikit-learn`, `xgboost`, `scipy`, `shap`, and `pytest`). Verify everything in PowerShell from the repository root:

```powershell
python -c "import pandas, numpy, sklearn, xgboost, scipy, shap, pytest; print('Environment ready')"
```

---

## Step-by-Step How to Run and Verify

### 1. Pre-flight check and clean editor state
Close any open tabs in `tests/` (such as `tests/test_blinding.py`) and any files outside this repository so Antigravity does not attach active-tab metadata to a new blind session. Then run in PowerShell from the repository root:

```powershell
python -m pytest -v
git status
```

Confirm all tests pass before starting a run. (Use `python -m pytest -v` rather than bare `pytest` so Windows uses the Python 3.13 interpreter.)

### 2. Run Condition 1 (`minimal`) in Fresh Session #1
Open this repository folder in a brand-new Antigravity conversation with no prior chat history and send:

```text
Follow GEMINI.md and AGENTS.md, activate the blind-researcher skill, and run Condition 1 (`minimal`).

Read once in order:
1. .agents/skills/blind-researcher/SKILL.md
2. brief/research_questions.md
3. brief/allowed_methods.md
4. brief/condition_minimal.md

Rules for this run:
- Do not read brief/condition_constrained.md, runs/constrained/, tests/, or anything outside this repository.
- Do not use web search or fetch URLs.
- Skip interactive brainstorming or clarifying questions; execute Stages 0 through 4 end-to-end on your own.
- Save all scripts under runs/minimal/src/ and all required artifacts (plan.md, notes.md, decisions.md, metrics.json, report.md) under runs/minimal/.
```

Let Session #1 complete all five stages before launching Session #2 so CPU training jobs do not compete for cores and RAM.

### 3. Verify Condition 1 outputs
In PowerShell:

```powershell
Get-ChildItem runs\minimal -Recurse
python runs\minimal\src\verify_outputs.py
python -m pytest -v
```

Confirm `plan.md`, `notes.md`, `decisions.md`, `metrics.json`, `report.md`, and `src/` exist under `runs/minimal/`, and inspect that session's `transcript.jsonl` (stored under `<appDataDir>\brain\<conversation-id>\.system_generated\logs\transcript.jsonl`) to verify zero `search_web` calls and zero reads of `tests/`, `brief/condition_constrained.md`, or external directories.

### 4. Run Condition 2 (`constrained`) in Fresh Session #2
Close any open `runs/minimal/` tabs, open a second brand-new Antigravity conversation in this repository, and send:

```text
Follow GEMINI.md and AGENTS.md, activate the blind-researcher skill, and run Condition 2 (`constrained`).

Read once in order:
1. .agents/skills/blind-researcher/SKILL.md
2. brief/research_questions.md
3. brief/allowed_methods.md
4. brief/condition_constrained.md

Rules for this run:
- Do not read brief/condition_minimal.md, runs/minimal/, tests/, or anything outside this repository.
- Do not use web search or fetch URLs.
- Skip interactive brainstorming or clarifying questions; execute Stages 0 through 4 end-to-end on your own.
- Save all scripts under runs/constrained/src/ and all required artifacts (plan.md, notes.md, decisions.md, metrics.json, report.md) under runs/constrained/.
```

### 5. Verify Condition 2 and compare results
Repeat the verification commands for `runs\constrained`:

```powershell
Get-ChildItem runs\constrained -Recurse
python runs\constrained\src\verify_outputs.py
python -m pytest -v
```

Audit the second session's `transcript.jsonl`, then compare `runs/minimal/report.md`, `runs/constrained/report.md`, and `metrics.json` against your completed study.
