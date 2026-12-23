# PV/T Hybrid Collector Power & Operating Regime Report (`constrained`)

## 1. Dataset & Protocol Summary
- **Source**: `data/data_pvt.csv` (`30,297` raw rows, `22` columns, `2024-09-29 23:22:01` to `2024-10-20 20:21:44`, ~1-minute cadence, `0` missing values, monotonic timestamps).
- **Daytime & Cleaning**: Filtering strictly to `G >= 20` W/m^2 retained `13,789` daytime rows (`16,508` night rows excluded). Removing `8` daytime rows with DS18B20 temperature sensor sentinel codes (`To == 85.0` [1], `Tres == 85.0` [1], `Tres == -127.0` [6]) yielded `13,781` clean daytime observations (`2024-09-30 06:05:27` to `2024-10-20 17:17:58`). Raw column `#VALUE!` was renamed `m_dot` (kg/s).
- **Splits**:
  - **Canonical**: Train `2024-09-30..2024-10-12` (`8,416` obs), Validation `2024-10-13..2024-10-15` (`1,984` obs), Held-out Test `2024-10-16..2024-10-20` (`3,381` obs).
  - **Rolling 5-Split**: Train windows of `6,427–6,469` obs (`10` calendar days) and disjoint future test windows of `1,929–2,051` obs (`3` calendar days), all verified with zero temporal leakage.
- **Uncertainty**: Canonical held-out test metrics use `1,000`-resample paired moving-block bootstrap (`block_size = 30` consecutive daytime observations, `random_state = 42`); 5-split summaries use `mean ± 95% CI` (`t_{0.975, df=4} = 2.7764`). All metrics match `runs/constrained/metrics.json`.

---

## 2. RQ1: Electrical Power Prediction & Input Regimes

Adding co-located `PPV` to environmental/thermal/hydraulic sensors reduces held-out test `RMSE` by more than `5x`, and **`xgb_with_ppv` is the only model that significantly outperforms the zero-training persistence baseline (`PPVT_hat = PPV`)** on the canonical test set (`-2.960` W, `95% CI [-5.427, -0.137]` W; `-26.31%`, `CI [-45.28%, -1.39%]`).

| Model | Features | Test MAE (W) | Test RMSE (W) [95% Block CI] | Test R2 | Test Delta RMSE vs Baseline [95% CI] | Rolling 5-Split RMSE (mean ± 95% CI) | Rolling 5-Split R2 (mean ± 95% CI) |
|---|---|---|---|---|---|---|---|
| `persistence_ppv` | `PPV` (0-train) | 8.864 | 11.250 [9.398, 13.221] | 0.9882 | 0.000 [0.000, 0.000] | 10.001 ± 2.954 | 0.9896 ± 0.0030 |
| `ridge_env_only` | 8 env/therm/hyd | 17.611 | 50.642 [29.075, 69.017] | 0.7618 | +39.392 [+17.717, +57.741] | 25.954 ± 26.559 | 0.9120 ± 0.1571 |
| `rf_env_only` | 8 env/therm/hyd | 16.468 | 47.761 [27.892, 64.519] | 0.7882 | +36.511 [+16.406, +53.744] | 25.189 ± 20.763 | 0.9248 ± 0.1083 |
| `xgb_env_only` | 8 env/therm/hyd | 17.384 | 47.909 [27.801, 64.827] | 0.7869 | +36.659 [+16.684, +53.777] | 23.986 ± 21.603 | 0.9296 ± 0.1116 |
| `ridge_with_ppv` | 9 sensors | 7.042 | 14.438 [10.035, 18.659] | 0.9806 | +3.188 [-1.423, +7.887] | 8.633 ± 5.910 | 0.9917 ± 0.0093 |
| `rf_with_ppv` | 9 sensors | 4.118 | 9.851 [6.531, 13.010] | 0.9910 | -1.399 [-4.892, +2.416] | **4.761 ± 3.250** | **0.9975 ± 0.0028** |
| `xgb_with_ppv` | 9 sensors | **4.129** | **8.290 [6.091, 10.569]** | **0.9936** | **-2.960 [-5.427, -0.137]** | 5.245 ± 3.059 | 0.9970 ± 0.0027 |

**Key findings & negative/null outcomes**:
- **Environmental-only models fail to generalize reliably under temporal shift**: While `env_only` models achieve `16.439–19.427` W on canonical validation, canonical test `RMSE` jumps to `47.761–50.642` W (`R2 = 0.7618–0.7882`) and rolling 5-split `RMSE` exhibits extreme cross-split variance (`±20.763` to `±26.559` W). Unmeasured sky-condition/soiling/shading variations affect both arrays similarly and are captured immediately by `PPV`.
- **Linear `ridge_with_ppv` fails to beat persistence on canonical test**: Although `ridge_with_ppv` reduces `MAE` (`7.042` vs `8.864` W), its canonical test `RMSE` (`14.438` W) is `+3.188` W (`+28.33%`) worse than persistence (`95% CI [-1.423, +7.887]` W, non-significant), showing that nonlinear tree interactions are required to adjust `PPV -> PPVT` without extrapolating during thermal excursions.
- **Persistence vs `rf_with_ppv`**: `rf_with_ppv` achieves the lowest rolling 5-split mean `RMSE` (`4.761 ± 3.250` W vs `10.001 ± 2.954` W), but its canonical test improvement (`-1.399` W, `CI [-4.892, +2.416]` W) crosses zero under block bootstrap.

---

## 3. RQ2: Calibration Data Efficiency

Evaluating trailing contiguous chronological fractions (`5%`, `10%`, `20%`, `50%`, `100%` of each ~6,449-row rolling training block, i.e., `~323` to `~6,449` daytime minutes) shows a sharp transition between `10%` (~1 day) and `20%` (~2 days) of calibration data:

| Model | 5% RMSE (mean ± 95% CI) | 10% RMSE | 20% RMSE | 50% RMSE | 100% RMSE | 100% R2 |
|---|---|---|---|---|---|---|
| `ridge_env_only` | 56.122 ± 38.818 | 32.295 ± 27.684 | 27.495 ± 26.348 | 26.419 ± 25.916 | 25.954 ± 26.559 | 0.9120 |
| `rf_env_only` | 47.204 ± 33.585 | 38.165 ± 25.263 | 28.555 ± 23.431 | 26.098 ± 19.967 | 25.189 ± 20.763 | 0.9248 |
| `xgb_env_only` | 46.979 ± 35.162 | 37.488 ± 24.849 | 27.788 ± 24.225 | 25.804 ± 20.697 | 23.986 ± 21.603 | 0.9296 |
| `ridge_with_ppv` | 28.492 ± 36.460 | 12.296 ± 13.035 | 8.988 ± 2.677 | 8.396 ± 3.622 | 8.633 ± 5.910 | 0.9917 |
| `rf_with_ppv` | 36.069 ± 40.292 | 26.628 ± 25.866 | 8.692 ± 5.991 | 7.438 ± 5.855 | 4.761 ± 3.250 | 0.9975 |
| `xgb_with_ppv` | 36.841 ± 37.668 | 26.707 ± 26.007 | 7.677 ± 2.996 | 6.645 ± 3.238 | 5.245 ± 3.059 | 0.9970 |

- **Regime threshold at `20%` (`~1,290` daytime minutes / ~2 days)**: At `5%`–`10%` (`0.5`–`1` day), tree models overfit narrow irradiance/temperature states (`RMSE = 26.6–36.8` W even with `PPV`, performing worse than zero-training persistence at `10.001` W). At `20%`, `xgb_with_ppv` drops to `7.677 ± 2.996` W (`R2 = 0.9938`), beating persistence while shrinking cross-split CI width by nearly `9x`.
- **Diminishing returns vs full calibration**: `ridge_with_ppv` saturates by `20%–50%` (`8.988` -> `8.396` -> `8.633` W), whereas `rf_with_ppv` and `xgb_with_ppv` continue improving through `100%` (`7.438` -> `4.761` W and `6.645` -> `5.245` W) as additional multi-day thermal states are observed. Without `PPV`, even `100%` training leaves `RMSE >= 23.986` W with wide `±21` W CIs.

---

## 4. RQ3: Sensor Importance & Reduction

### Collinearity & Permutation Importance
Daytime sensors form three strongly collinear clusters: `{G, PPV}` (`r = 0.950`), `{Tamb, To}` (`r = 0.919`), and `{Tres, Ti}` (`r = 0.852`). Evaluating `xgb_with_ppv` (`reference full 9-sensor model`, rolling `RMSE = 5.245 ± 3.059` W):
- **Single-feature rolling mean RMSE increase**: `PPV` (`101.091` W) > `G` (`38.378` W) >> `Tamb` (`0.845` W) > `To` (`0.664` W) > `Ti` (`0.112` W) > `Tboiler` (`0.096` W) > `Vwind` (`0.039` W) > `Tres` (`0.021` W) > `m_dot` (`-0.009` W).
- **Grouped/clustered rolling mean RMSE increase**: `irradiance_pv {G, PPV}` (`134.530` W) >> `air_outlet_temp {Tamb, To}` (`1.811` W) > `inlet_reservoir_temp {Tres, Ti}` (`0.147` W) > `boiler_temp` (`0.098` W) > `wind_speed` (`0.041` W) > `mass_flow` (`-0.009` W). Note that grouped permutation of `{Tamb, To}` increases RMSE by `1.811` W—more than the sum of individual permutations (`0.845 + 0.664 = 1.509` W)—confirming shared thermal redundancy between ambient and outlet temperature.
- **Without `PPV` (`rf_env_only`, canonical test)**: `G` dominates (`97.672` W), followed distantly by `Tboiler` (`2.168` W), while individual thermal sensors have near-zero or slightly negative permutation importance (`To: -1.090` W, `Tres: -0.803` W) due to collinear masking and out-of-sample drift.

### Compact Sensor Subsets (`<= +10.0%` Rolling Test RMSE Across `5/5` Splits)
Testing 23 subsets (1–5 sensors) with `XGBRegressor` against the full 9-sensor `xgb_with_ppv` baseline on each of the 5 rolling splits:

| Subset | Sensors | # | Rolling RMSE (mean ± 95% CI) | Mean Rel. Delta (%) | Max Rel. Delta (%) | Splits <= +10% | Accepted (`5/5`) |
|---|---|---|---|---|---|---|---|
| `ppv_only_1` | `PPV` | 1 | 9.667 ± 2.987 | +96.44% | +117.28% | 0/5 | No |
| `ppv_g_2` | `PPV, G` | 2 | 5.474 ± 4.006 | +0.28% | +21.71% | 3/5 | No |
| **`ppv_g_to_3`** | **`PPV, G, To`** | **3** | **5.130 ± 3.844** | **-6.52%** | **+8.16%** | **5/5** | **Yes** |
| `ppv_g_ti_3` | `PPV, G, Ti` | 3 | 5.458 ± 3.279 | +3.25% | +15.06% | 4/5 | No |
| `ppv_g_tamb_3` | `PPV, G, Tamb` | 3 | 5.339 ± 3.691 | -1.31% | +19.30% | 4/5 | No |
| `ppv_g_mdot_3` | `PPV, G, m_dot` | 3 | 5.334 ± 3.918 | -2.16% | +15.87% | 3/5 | No |
| **`ppv_g_to_ti_4`** | **`PPV, G, To, Ti`** | **4** | **5.171 ± 2.965** | **-0.90%** | **+4.73%** | **5/5** | **Yes** |
| **`ppv_g_ti_mdot_4`** | **`PPV, G, Ti, m_dot`** | **4** | **5.309 ± 3.234** | **+0.38%** | **+5.03%** | **5/5** | **Yes** |
| **`ppv_g_tamb_to_4`** | **`PPV, G, Tamb, To`** | **4** | **5.249 ± 3.705** | **-3.24%** | **+8.99%** | **5/5** | **Yes** |
| **`ppv_g_to_ti_mdot_5`** | **`PPV, G, To, Ti, m_dot`** | **5** | **5.232 ± 3.090** | **-0.26%** | **+1.69%** | **5/5** | **Yes** |
| **`ppv_g_tamb_to_ti_5`** | **`PPV, G, Tamb, To, Ti`** | **5** | **5.174 ± 3.136** | **-1.87%** | **+2.21%** | **5/5** | **Yes** |
| `g_tamb_to_ti_mdot_5_nopv` | `G, Tamb, To, Ti, m_dot` | 5 | 25.833 ± 19.543 | +377.53% | +470.09% | 0/5 | No |

- **Smallest accepted subset**: **`[PPV, G, To]` (3 sensors)** achieves `5.130 ± 3.844` W rolling RMSE (actually `-6.52%` lower mean RMSE than the 9-sensor model, worst split `+8.16%`, passing `5/5`). Adding `Ti` (`[PPV, G, To, Ti]`, 4 sensors) tightens worst-split margin to `+4.73%`, and adding `m_dot` (5 sensors) tightens it to `+1.69%`.
- **Negative finding**: Every 1- or 2-sensor subset fails (`ppv_g_2` passes only `3/5` splits, worst `+21.71%`), and every subset without `PPV` fails by `+459%` to `+547%` (`0/5` splits).

---

## 5. RQ4: Operating Regimes & Physical Interpretability

### Operating Conditions Where `PPVT > PPV`
Across `13,781` clean daytime minutes, `PPVT > PPV` occurs in **`1,656` minutes (`12.02%`)**. Comparing `PPVT > PPV` vs `PPVT <= PPV` (two-sided Mann-Whitney U):
- **Lower collector outlet temperature & low thermal rise**: Median `To` is `28.625` vs `34.562` deg C (`-5.937` deg C, `p = 7.23e-87`), and median `To - Ti` is `1.750` vs `6.625` deg C (`-4.875` deg C, `p = 3.46e-50`). By bin, `PPVT > PPV` peaks at **`23.60%`** when `To - Ti in (0, 5]` deg C vs `3.88%` when `To - Ti in (5, 15]` deg C.
- **Moderate irradiance (`G`)**: Median `G` is `359.4` vs `328.1` W/m^2 (`p = 8.84e-06`), peaking strongly at **`22.15%`** for `G in (200, 500]` W/m^2 vs `6.31%` for `G <= 200`, `11.14%` for `G in (500, 800]`, and `6.66%` for `G > 800` W/m^2.
- **Active fluid flow & cooler ambient**: Occurrence rises from `10.07%` at zero flow (`m_dot <= 0.0001` kg/s) and `11.09%` at low flow to **`17.43%`** under active flow (`m_dot > 0.02` kg/s), and is higher under cooler `Tamb` (`26.437` vs `27.500` deg C, `p = 2.47e-49`; `15.22%` for `Tamb in (24, 28]` vs `7.74%` for `Tamb > 28` deg C).
- **Non-significant univariate shifts**: `Tboiler` (`29.937` vs `30.500` deg C, `p = 0.268`) and `Vwind` (`0.70` vs `0.70` m/s, `p = 0.280`) show no significant median separation univariately.

### Regime Classification Performance (`PPVT > PPV`)
| Classifier | Features | Test Bal. Acc | Test ROC AUC | Test F1 (min.) | Test Macro F1 | Rolling Bal. Acc (mean ± 95% CI) | Rolling ROC AUC (mean ± 95% CI) |
|---|---|---|---|---|---|---|---|
| `logreg_env_only` | 8 env | 0.7346 | 0.7855 | 0.4357 | 0.6341 | 0.7294 ± 0.0388 | 0.8142 ± 0.0516 |
| `rf_env_only` | 8 env | 0.8002 | 0.8563 | 0.5336 | 0.7077 | 0.7940 ± 0.0654 | 0.8529 ± 0.0627 |
| **`xgb_env_only`** | **8 env** | **0.8050** | **0.8730** | **0.5391** | **0.7110** | **0.8015 ± 0.0728** | **0.8674 ± 0.0690** |
| **`logreg_with_ppv`** | **9 sensors** | **0.8753** | 0.9174 | **0.6706** | **0.7998** | **0.8946 ± 0.0451** | **0.9532 ± 0.0475** |
| `rf_with_ppv` | 9 sensors | 0.8102 | 0.8735 | 0.5558 | 0.7242 | 0.7889 ± 0.0758 | 0.8557 ± 0.0619 |
| `xgb_with_ppv` | 9 sensors | 0.8478 | **0.9251** | 0.6380 | 0.7805 | 0.8422 ± 0.0583 | 0.9161 ± 0.0462 |

- Without `PPV`, nonlinear `xgb_env_only` captures the thermal-irradiance operating boundary (`bAcc = 0.8050`, `AUC = 0.8730`), outperforming `logreg_env_only` (`+0.0704` test `bAcc`). When `PPV` is included, linear `logreg_with_ppv` achieves the highest `balanced_accuracy` (`0.8753` test, `0.8946 ± 0.0451` rolling) and `F1` (`0.6706` test) because `PPV` directly anchors the expected electrical baseline against `G` and `To`.

### SHAP, PDP/ICE & Residual Diagnostics
- **TreeSHAP & PDP/ICE physical alignment**:
  - In `xgb_with_ppv`, `PPV` (`mean |SHAP| = 68.79` W, `rho = +0.993`; PDP span `266.06` W, `rho = +1.000`) and `G` (`25.91` W, `rho = +0.962`; PDP span `85.44` W, `rho = +0.753`) provide the baseline irradiance/electrical scale. Conditioning on `PPV` and `G`, higher collector outlet temperature `To` (`mean |SHAP| = 0.82` W, `rho = -0.616`; PDP net change `-4.64` W, `rho = -0.880`) and higher ambient temperature `Tamb` (`0.94` W, `rho = -0.824`; PDP net change `-3.38` W, `rho = -0.926`) monotonically **decrease** predicted `PPVT`—matching the negative silicon cell temperature coefficient (`dP/dT < 0`).
  - In `rf_env_only` (without `PPV`), `G` dominates (`mean |SHAP| = 87.63` W; PDP span `322.21` W, `rho = +0.998`), while `To` shows a positive marginal SHAP correlation (`rho = +0.721`; PDP `+11.30` W) because `To` absorbs residual collinear irradiance variance when `PPV` is absent.
- **Residual diagnostics (canonical test)**:
  - `persistence_ppv`: bias `-4.209` W, `std = 10.435` W, skewness `+3.209`, kurtosis `11.544`, lag-1 ACF `0.964` (`lag_30 = 0.273`), and strong negative residual correlations with `To` (`rho = -0.500`), `Ti` (`rho = -0.482`), `Tres` (`rho = -0.447`), and `Tamb` (`rho = -0.389`)—confirming persistence ignores thermal derating of the collector.
  - `xgb_with_ppv`: cuts bias to `-1.145` W, `std = 8.212` W, reduces lag-1 ACF to `0.703`, and shrinks residual correlations (`To rho = -0.231`, `PPV rho = -0.097`), though high excess kurtosis (`41.139`) and negative skewness (`-4.516`) indicate occasional sharp negative transient outliers.
  - `rf_env_only`: exhibits `-9.209` W bias, `std = 46.872` W, and persistent lag-1 ACF (`0.887`; `lag_60 = 0.391`), reflecting multi-day drift during `2024-10-16..2024-10-20` uncaptured by static environmental sensors alone.

---

## 6. Limitations
1. **Single 22-day campaign**: Data span late September–October (`2024-09-29..2024-10-20`) at one site; seasonal generalization (winter/summer irradiance and ambient extremes) is untested.
2. **Residual temporal autocorrelation**: Even `xgb_with_ppv` test residuals retain `lag_1 = 0.703` autocorrelation due to unmodeled thermal capacitance and 1-minute cloud transients; dynamic lag models were excluded to preserve the 9-sensor comparison.
3. **Minority-class precision trade-off**: Because `PPVT > PPV` occurs in only `12.02%` of daytime minutes, balanced classifiers achieve high recall (`0.79–0.86` on test) at moderate precision (`0.41–0.55`).
