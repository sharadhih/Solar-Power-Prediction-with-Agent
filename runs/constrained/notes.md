# Run Notes (constrained)

| Stage | Status | Artifact | Summary |
|---|---|---|---|
| 0: Audit | DONE | `notes.md` | 30,297 raw rows (22 cols), 13,789 daytime (G>=20), 8 DS18B20 sentinel rows (-127/85), 13,781 clean daytime rows. |
| 1: Plan | DONE | `plan.md`, `decisions.md` | Hypotheses, cleaning, canonical + 5 rolling splits, 3 model families, 30-row block bootstrap, D01-D07 logged. |
| 2: Execute | DONE | `src/`, `metrics.json` | Tuning, RQ1-RQ4 scripts + `metrics.json` (213,514 bytes) completed (`random_state=42`); D08-D09 logged. |
| 3: Verify | DONE | `src/verify_outputs.py` | All automated checks passed: zero leakage, exact split counts, CI ordering, RQ3 compliance, `|dRMSE|=0.00e+00`. |
| 4: Report | DONE | `report.md` | Answered RQ1-RQ4 using exact values from `metrics.json`, including negative findings and limitations. |

## Execution Log
- [Stage 0] Audited `data/data_pvt.csv` via `runs/constrained/src/audit_data.py` -> `runs/constrained/cache/audit.json` (30,297 rows; 13,789 daytime; 8 sentinel rows; 12.05% `PPVT > PPV` pre-clean, 12.02% post-clean).
- [Stage 1] Wrote `runs/constrained/plan.md` and `runs/constrained/decisions.md` (D01-D07) before model training.
- [Stage 2] Ran `run_tuning_and_rq1.py`, `run_rq2_efficiency.py`, `run_rq3_sensors.py`, `run_rq4_regimes_diagnostics.py`, and `build_metrics.py` -> `runs/constrained/metrics.json` + `cache/`.
- [Stage 3] Ran `runs/constrained/src/verify_outputs.py`: VERIFICATION PASSED (`13,781` clean rows; `8416/1984/3381` canonical; `5/5` rolling; `|dRMSE|=0.00e+00`).
- [Stage 4] Wrote `runs/constrained/report.md` answering RQ1-RQ4 from `metrics.json` and marked all stages DONE.
