# Research Questions

## Dataset Overview
File: `data/data_pvt.csv` (1-minute monitoring log over 22 calendar days, `30,297` rows, `22` columns).

| Column(s) | Unit | Description |
|---|---|---|
| `Day`, `Time` | date, time | Calendar date and local clock timestamp |
| `I1`, `I2` | A | Currents of conventional PV modules 1 and 2 |
| `V1`, `V2` | V | Voltages of conventional PV modules 1 and 2 |
| `PPV1`, `PPV2` | W | Electrical power of conventional PV modules 1 and 2 |
| `I3`, `I4` | A | Currents of hybrid PV/T collectors 1 and 2 |
| `V3`, `V4` | V | Voltages of hybrid PV/T collectors 1 and 2 |
| `PPVT1`, `PPVT2` | W | Electrical power of hybrid PV/T collectors 1 and 2 |
| `Tamb` | deg C | Ambient air temperature |
| `Tboiler` | deg C | Boiler tank temperature |
| `To` | deg C | PV/T fluid outlet temperature |
| `Tres` | deg C | Thermal reservoir temperature |
| `Ti` | deg C | PV/T fluid inlet temperature |
| `G` | W/m^2 | Solar irradiance (pyranometer) |
| `#VALUE!` | kg/s | Fluid mass flow rate (stored under raw `#VALUE!` header in the source export) |
| `Vwind` | m/s | Wind speed |

## Target & Array Definitions
- Hybrid PV/T per-module electrical power (target): `PPVT = (PPVT1 + PPVT2) / 2`
- Conventional PV per-module electrical power: `PPV = (PPV1 + PPV2) / 2`

## Questions to Answer
1. **RQ1 (Electrical Power Prediction & Input Regimes)**: How accurately can `PPVT` be predicted using environmental, thermal, and hydraulic inputs alone compared with models that also include co-located conventional PV power (`PPV`) and a zero-training physical persistence baseline (`PPVT_hat = PPV`)? Quantify differences with `95%` confidence intervals.
2. **RQ2 (Calibration Data Efficiency)**: How do predictive error and variance across splits behave when training on smaller contiguous fractions (`5%`, `10%`, `20%`, `50%`, `100%`) of chronological training records?
3. **RQ3 (Sensor Importance & Reduction)**: Which sensors carry the predictive signal (accounting for collinearity), and which compact sensor subsets stay within `+10.0%` test RMSE of the full nine-sensor model consistently across splits?
4. **RQ4 (Operating Regimes & Physical Interpretability)**: Under what operating conditions does `PPVT > PPV` occur, how well can classifiers predict that regime, and do feature attributions, response curves, and residual diagnostics align with physical expectations?
