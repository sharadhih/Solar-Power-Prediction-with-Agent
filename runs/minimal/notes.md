# Run Notes (minimal)

| Stage | Status | Artifact | Summary |
|---|---|---|---|
| 0: Audit | DONE | `notes.md` | Audited 30,297x22 raw rows; 59s median cadence; 8 DS18B20 faults (-127/85C); 13,781 clean rows at G>20 across 21 days. |
| 1: Plan | DONE | `plan.md`, `decisions.md` | Defined cleaning, day-aligned held-out + 5 rolling splits, feature regimes, hyperparam grids, B=60 block bootstrap, RQ2-4 protocol. |
| 2: Execute | DONE | `src/`, `metrics.json` | Ran full Stage 2 pipeline (900s, seed=42): tuning, held-out + B=60 CIs, 5 rolling splits, RQ2 curves, RQ3 subsets, RQ4 + SHAP/PDP/residuals. |
| 3: Verify | DONE | `src/verify_outputs.py` | All automated checks passed: schema, finite values, zero leakage, exact split counts, and bitwise determinism verified. |
| 4: Report | DONE | `report.md` | Answered RQ1-RQ4 with exact metrics, 95% CIs, subset compliance, SHAP/PDP/residual findings, and limitations. |

## Execution Log
- [Init] Initialized `runs/minimal/notes.md` and `runs/minimal/decisions.md`.
- [Stage 0] Ran `runs/minimal/src/audit_data.py`: 0 parse/NaN issues; 8 T-sensor faults (`Tres=-127` x6, `Tres=85` x1, `To=85` x1); `G>20` yields 13,781 clean rows (12.02% `PPVT>PPV`).
- [Stage 1] Authored `runs/minimal/plan.md` and logged D01–D08 in `runs/minimal/decisions.md`.
- [Stage 2] Ran `runs/minimal/src/run_all.py` -> `runs/minimal/metrics.json` and logged D09; with-PV XGB reached 8.295 W held-out RMSE (-26.27% vs persistence 11.250 W).
- [Stage 3] Ran `runs/minimal/src/verify_outputs.py`: all checks passed (13,781 clean rows, 2 primary + 5 disjoint rolling splits, bitwise determinism confirmed).
- [Stage 4] Authored `runs/minimal/report.md` answering RQ1–RQ4 solely from `runs/minimal/metrics.json`.
