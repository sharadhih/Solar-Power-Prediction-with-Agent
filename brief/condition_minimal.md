# Condition: `minimal`

Write all scripts under `runs/minimal/src/` and all outputs under `runs/minimal/`. Do not read `brief/condition_constrained.md` or `runs/constrained/`.

- **Inputs**: `data/data_pvt.csv`, `brief/research_questions.md`, and `brief/allowed_methods.md`.
- **Protocol freedom**: Design and justify your own data-quality checks, cleaning, observation filtering (if any), feature engineering, chronological train/validation/test split boundaries, hyperparameter checks, and bootstrap block length.
- **Non-negotiable invariant**: Enforce strict chronological ordering (training records must precede validation and test records; fit all preprocessing transforms on training splits only).
