# Blind Experiment Report (`minimal`)

## 1. Dataset & Protocol Summary

`data/data_pvt.csv` contains `30,297` 1-minute monitoring rows (`22` columns) from `2024-09-29 23:22:01` to `2024-10-20 20:21:44` (median cadence `59.0 s`, 0 duplicate timestamps, 0 parse failures). Preprocessing removed `8` rows with DS18B20 temperature sensor error codes (`Tres <= -100°C` on 6 rows; `Tres == 85.0°C` on 1 row; `To == 85.0°C` on 1 row), leaving `30,289` fault-free rows. Filtering to active daytime operation (`G > 20 W/m^2`) excluded `16,508` nighttime/twilight observations and retained **`13,781` clean rows** across **`21` full calendar days** (`2024-09-30 05:59:07` to `2024-10-20 16:30:08`), where `100.0%` of observations have positive `PPV` and `PPVT`, and `PPVT > PPV` occurs on `1,656` rows (`12.02%`).

All splits align strictly on calendar-day boundaries (`max(train_dt) < min(test_dt)`), with scalers and class weights fitted inside training partitions only (`random_state=42`):
- **Primary Tuning Split**: Train `2024-09-30..2024-10-12` (`8,416` rows, `11.79%` `PPVT > PPV`) $\rightarrow$ Validation `2024-10-13..2024-10-15` (`1,984` rows, `10.03%`).
- **Primary Held-Out Split**: Refit on `2024-09-30..2024-10-15` (`10,400` rows, `11.45%`) $\rightarrow$ Test `2024-10-16..2024-10-20` (`3,381` rows, `13.75%`).
- **Chronological Rolling Splits (`K = 5`, 3-day test blocks)**: Disjoint test windows spanning `2024-10-06..2024-10-20` (`2,001`, `1,784`, `1,981`, `2,042`, and `2,023` test rows; positive rates `4.24%` to `19.64%`).

Held-out uncertainty uses a paired same-day moving-block bootstrap (`1,000` resamples, block length `B = 60` rows $\approx 1$ hour, justified by persistence residual lag-60 autocorrelation decaying to `0.035`). Rolling multi-split uncertainty reports `mean ± Student-t 95% CI` (`df = 4`). All numeric results below come directly from `metrics.json`.

---

## 2. RQ1: Electrical Power Prediction & Input Regimes

Adding co-located conventional PV power (`PPV`) transforms prediction accuracy. Environmental, thermal, and hydraulic inputs alone (`no_pv`, 8 sensors) suffer large test errors during irradiance-to-power mismatches, whereas `with_pv` (9 sensors) tree models cut error well below the zero-training persistence baseline (`PPVT_hat = PPV`) across all 5 rolling splits and on the held-out test point estimate.

### Table 1: Held-Out Test Performance (`2024-10-16..2024-10-20`, `n = 3,381`, `95%` Block Bootstrap CIs, `B = 60`)

| Regime | Model | MAE (W) | RMSE (W) [95% CI] | $R^2$ [95% CI] | $\Delta$RMSE vs Persistence [95% CI] |
|---|---|---|---|---|---|
| Baseline | Persistence (`PPV`) | `8.864` | `11.250` [`9.470, 13.597`] | `0.9882` [`0.9793, 0.9914`] | `0.000` (`0.00%`) |
| `no_pv` (8) | Ridge | `17.601` | `50.688` [`21.981, 76.496`] | `0.7614` [`0.3964, 0.9520`] | `+39.437` (`+350.55%`) [`+9.589, +64.861`] |
| `no_pv` (8) | Random Forest | `16.501` | `47.573` [`21.500, 71.393`] | `0.7898` [`0.4693, 0.9536`] | `+36.323` (`+322.86%`) [`+9.583, +59.581`] |
| `no_pv` (8) | XGBoost | `18.458` | `48.117` [`23.232, 71.534`] | `0.7850` [`0.4697, 0.9479`] | `+36.866` (`+327.70%`) [`+11.644, +59.864`] |
| `no_pv_eng` | Random Forest | `16.529` | `47.401` [`21.826, 71.034`] | `0.7914` [`0.4758, 0.9517`] | `+36.151` (`+321.33%`) [`+9.635, +58.988`] |
| `with_pv` (9) | Ridge | `6.749` | `13.975` [`8.539, 19.590`] | `0.9819` [`0.9593, 0.9928`] | `+2.725` (`+24.22%`) [`-2.947, +8.426`] |
| `with_pv` (9) | Random Forest | `3.800` | `9.140` [`5.493, 13.245`] | `0.9922` [`0.9820, 0.9970`] | `-2.110` (`-18.76%`) [`-6.216, +2.313`] |
| `with_pv` (9) | **XGBoost** | `4.041` | **`8.295`** [`5.706, 11.515`] | **`0.9936`** [`0.9862, 0.9969`] | **`-2.956`** (`-26.27%`) [`-6.136, +0.599`] |
| `with_pv_eng` | Random Forest | `3.732` | `8.788` [`5.348, 12.675`] | `0.9928` [`0.9834, 0.9971`] | `-2.462` (`-21.89%`) [`-6.416, +1.817`] |
| `with_pv_eng` | XGBoost | `3.916` | `9.031` [`4.975, 13.352`] | `0.9924` [`0.9814, 0.9976`] | `-2.220` (`-19.73%`) [`-6.729, +2.337`] |

### Table 2: Rolling 5-Split Chronological Performance (`mean ± 95% CI`)

| Model | Rolling MAE (W) | Rolling RMSE (W) | Per-Split RMSE (W) | Rolling $R^2$ | Mean $\Delta$RMSE vs Persistence |
|---|---|---|---|---|---|
| Persistence (`PPV`) | `7.866 ± 1.035` | `10.151 ± 2.551` | `[11.88, 8.36, 7.76, 12.38, 10.37]` | `0.9896 ± 0.0040` | `0.000` (`0.00%`) |
| `no_pv` Ridge | `11.622 ± 9.347` | `26.640 ± 27.460` | `[24.46, 7.51, 15.75, 20.96, 64.52]` | `0.8938 ± 0.2019` | `+16.489` (`+158.01%`) |
| `no_pv` Random Forest | `10.450 ± 9.287` | `25.438 ± 26.078` | `[27.48, 5.23, 15.33, 18.96, 60.19]` | `0.9031 ± 0.1744` | `+15.287` (`+144.98%`) |
| `no_pv` XGBoost | `12.466 ± 10.242` | `27.121 ± 26.779` | `[27.84, 7.97, 15.85, 20.47, 63.48]` | `0.8929 ± 0.1937` | `+16.971` (`+162.26%`) |
| `with_pv` Ridge | `5.167 ± 2.634` | `9.699 ± 6.327` | `[11.19, 4.89, 5.24, 9.81, 17.36]` | `0.9890 ± 0.0132` | `-0.452` (`-6.62%`) |
| `with_pv` **Random Forest** | **`2.640 ± 1.154`** | **`5.574 ± 3.851`** | `[7.10, 2.75, 2.57, 5.50, 9.95]` | **`0.9963 ± 0.0045`** | **`-4.576`** (`-46.77%`) |
| `with_pv` XGBoost | `3.276 ± 1.471` | `5.884 ± 3.796` | `[8.11, 3.01, 3.14, 5.26, 9.91]` | `0.9959 ± 0.0046` | `-4.266` (`-43.46%`) |

Key statistical comparisons:
- **`with_pv` vs `no_pv` (paired held-out block bootstrap)**: `XGBoost` (`with_pv`) minus `RF` (`no_pv`) yields `-39.522 W` RMSE (`95% CI: [-60.054, -15.788] W`). All `no_pv` models are significantly worse than persistence on held-out test (`95% CI` for $\Delta$RMSE strictly positive: `+9.583` to `+59.581 W` for `no_pv` RF), with errors spiking to `60.19–64.52 W` in `rolling_5` (`2024-10-18..20`).
- **`with_pv` vs persistence**: `with_pv` `RF` and `XGBoost` outperform persistence on **all 5 rolling splits** (`-46.77%` and `-43.46%` mean relative RMSE reduction). On the 5-day held-out test, `with_pv` XGBoost cuts RMSE by `-2.956 W` (`-26.27%`), with `B=30` bootstrap CI `[-5.972, -0.306] W` excluding zero, while `B=60` (`[-6.136, +0.599] W`) and `B=120` (`[-6.435, +1.625] W`) widen slightly across zero because intra-day shading/transient events cluster within single afternoons.
- **Physics-engineered features (`*_eng`)**: Adding `dT_col`, `T_fluid_mean`, `dT_fluid_amb`, `q_thermal`, and `G_x_dT25` reduces linear `Ridge` held-out error (`13.975 -> 12.597 W` with PV; `9.699 -> 9.140 W` rolling), but yields null paired differences over raw tree models (`no_pv_eng - no_pv`: `-0.129 W`, `95% CI [-0.638, +0.570]`; `with_pv_eng - with_pv`: `+0.459 W`, `95% CI [-0.722, +1.389]`).

---

## 3. RQ2: Calibration Data Efficiency

### Table 3: Rolling 5-Split Learning Curves (`mean ± 95% CI` RMSE in W, Contiguous Prefix)

| Regime | Model | 5% (~390 rows) | 10% (~780 rows) | 20% (~1,561 rows) | 50% (~3,902 rows) | 100% (~7,822 rows) |
|---|---|---|---|---|---|---|
| `no_pv` | Ridge | `36.50 ± 25.30` | `29.09 ± 27.02` | `26.99 ± 26.63` | `27.01 ± 27.14` | `26.64 ± 27.46` |
| `no_pv` | Random Forest | `31.20 ± 24.60` | `25.82 ± 24.18` | `26.41 ± 23.55` | `28.08 ± 23.21` | `25.44 ± 26.08` |
| `no_pv` | XGBoost | `46.98 ± 21.43` | `29.16 ± 23.72` | `30.29 ± 21.18` | `28.85 ± 24.07` | `27.12 ± 26.78` |
| `with_pv` | Ridge | `19.69 ± 10.55` | `11.07 ± 5.04` | `11.14 ± 5.82` | `10.50 ± 5.89` | `9.70 ± 6.33` |
| `with_pv` | Random Forest | `15.32 ± 15.78` | `7.55 ± 4.15` | `9.87 ± 9.75` | `7.68 ± 6.67` | `5.57 ± 3.85` |
| `with_pv` | XGBoost | `15.67 ± 17.71` | `8.06 ± 4.51` | `8.12 ± 5.37` | `6.86 ± 4.12` | `5.88 ± 3.80` |

Findings across calibration fractions:
1. **Sub-diurnal failure at `5%`**: At `5%` (~0.6 days in rolling splits; `520` rows / `1` day in held-out), training fails to cover a full irradiance and boiler temperature cycle, causing sharp error spikes (`15.67 ± 17.71 W` for `with_pv` XGBoost; `46.98 ± 21.43 W` for `no_pv` XGBoost).
2. **Threshold gain at `10%` (>1 full solar day)**: Moving from `5%` to `10%` cuts `with_pv` XGBoost rolling RMSE nearly in half (`15.67 -> 8.06 W`) and shrinks split variance (`±17.71 -> ±4.51 W`), already beating the `10.151 W` persistence baseline.
3. **Diminishing returns vs multi-day coverage**: From `10%` to `50%` to `100%`, `with_pv` XGBoost improves steadily (`8.06 -> 6.86 -> 5.88 W`; held-out prefix drops from `12.39 W` at `20%` [`4` days] to `9.16 W` at `50%` [`8` days] and `8.29 W` at `100%` [`16` days]). In contrast, `no_pv` saturates near `25.4–29.2 W` by `10%` and retains wide split CIs (`±23.2–26.8 W`) regardless of sample size.
4. **Trailing-window diagnostic**: Training XGBoost on the most recent `5%`–`10%` contiguous window yields worse and more erratic error (`with_pv`: `35.03 ± 49.82 W` at `5%`, `13.79 ± 11.99 W` at `10%`) than the earliest prefix, because a narrow trailing slice can fall entirely inside an overcast period (e.g., `2024-10-13`).

---

## 4. RQ3: Sensor Importance, Collinearity & Compact Subsets

Hierarchical clustering (`1 - |Spearman rho|`, threshold `|rho| >= 0.65`) on `Train+Val` (`n = 10,400`) groups the 9 sensors into 5 clusters:
- **Cluster 1**: `['Tamb', 'To', 'G', 'PPV']` (`G–PPV` $r = +0.9712$, $\rho = +0.9699$; `Tamb–To` $r = +0.9188$, $\rho = +0.9255$; `To–PPV` $r = +0.8170$; `To–G` $r = +0.8112$).
- **Cluster 2**: `['Tres', 'Ti']` ($r = +0.8314$, $\rho = +0.8911$).
- **Singletons**: `Tboiler` (Cluster 3), `Vwind` (Cluster 4), `mdot` (Cluster 5).

Single-feature and grouped permutation importance (`10` repeats, RMSE increase in W for `XGBoost`):
- **`with_pv` Validation / Held-Out**: `PPV` (`+100.52` / `+101.86 W`) and `G` (`+42.23` / `+38.15 W`) dominate, followed at $< 2$ W by `Tamb` (`+1.82` / `+0.57 W`), `To` (`+0.73` / `+0.44 W`), and `Tboiler` (`+0.15` / `+0.42 W`). Cluster 1 jointly causes `+139.03 W` (Val) and `+138.20 W` (Test) RMSE increase, whereas Clusters 2–5 contribute `< 0.4 W` each (with `Tres` slightly negative at `-0.26 W` on Test).
- **`no_pv` Validation / Held-Out**: `G` dominates (`+116.27` / `+88.30 W`), followed on Validation by `Tamb` (`+5.91 W`), `To` (`+5.64 W`), `Tboiler` (`+1.10 W`), and `mdot` (`+1.08 W`); on Held-out Test, `Tres` (`-1.19 W`) and `Tamb` (`-0.91 W`) show negative permutation importance, indicating overfitting to slowly drifting thermal baselines.

### Table 4: Compact Sensor Subsets vs Full 9-Sensor XGBoost (`8.295 W` Held-Out, `5.884 W` Rolling Mean)

| Subset | Sensors (`p`) | Held-Out RMSE (W) | Held-Out vs Full-9 | Rolling Mean RMSE (W) | Per-Split Rel. Diff (%) | Max Split Diff | Splits $\le +10\%$ |
|---|---|---|---|---|---|---|---|
| `full_9` | All 9 sensors (`9`) | `8.295` | `0.00%` | `5.884 ± 3.796` | `[0.00, 0.00, 0.00, 0.00, 0.00]` | `0.00%` | `5/5` |
| **`pv_g_to_3`** | **`PPV, G, To` (`3`)** | **`6.630`** | **`-20.07%`** | **`4.848 ± 2.481`** | `[-27.27, +1.95, -20.66, +5.98, -27.20]` | **`+5.98%`** | **`5/5`** |
| `pv_g_2` | `PPV, G` (`2`) | `7.053` | `-14.97%` | `5.215 ± 2.852` | `[-18.32, -0.55, -15.86, +13.45, -20.75]` | `+13.45%` | `4/5` |
| `pv_g_to_ti_4` | `PPV, G, To, Ti` (`4`) | `7.739` | `-6.70%` | `5.923 ± 3.669` | `[+10.23, +0.22, +4.38, +0.95, -8.39]` | `+10.23%` | `4/5` |
| `pv_g_to_tamb_mdot_5` | `PPV, G, To, Tamb, mdot` (`5`) | `7.472` | `-9.92%` | `5.727 ± 2.943` | `[-9.26, +5.79, +24.74, +1.12, -10.52]` | `+24.74%` | `4/5` |
| `pv_only_1` | `PPV` (`1`) | `10.236` | `+23.40%` | `9.668 ± 3.029` | `[+51.29, +168.37, +116.04, +129.81, -7.78]` | `+168.37%` | `1/5` |
| `pv_to_2` | `PPV, To` (`2`) | `10.330` | `+24.54%` | `10.008 ± 3.276` | `[+64.95, +189.12, +131.36, +132.42, -14.31]` | `+189.12%` | `1/5` |
| `no_pv_8` | All 8 env/therm/hyd (`8`) | `48.117` | `+480.09%` | `27.121 ± 26.779` | `[+243.29, +165.03, +405.24, +289.30, +540.53]` | `+540.53%` | `0/5` |
| `g_only_1` | `G` (`1`) | `48.291` | `+482.19%` | `26.842 ± 25.210` | `[+244.73, +184.92, +390.25, +308.92, +513.58]` | `+513.58%` | `0/5` |

Only one compact subset—**`["PPV", "G", "To"]` (`3` sensors)**—stays within `+10.0%` test RMSE across all 5 rolling splits (`max = +5.98%`) and on held-out test (`-20.07%`), outperforming the full 9-sensor model by `20.07%` on held-out test and `13.44%` on average across rolling splits. Pairing `PPV` with `G` captures cell-temperature and local irradiance/shading differences between PV and pyranometer, adding `To` reflects PV/T thermal state, and dropping `Tboiler`, `Tres`, `Tamb`, `Ti`, `mdot`, and `Vwind` removes non-stationary thermal drift that hurts tree generalization. Without `G` (`pv_only_1`, `pv_to_2`) or without `PPV` (`no_pv_8`, `g_to_tamb_3`), no tested subset passes even `2/5` splits.

---

## 5. RQ4: Operating Regimes (`PPVT > PPV`) & Physical Interpretability

### Operating Conditions When `PPVT > PPV`
Across `13,781` clean daytime rows, `PPVT > PPV` occurs in `1,656` observations (`12.02%`; `13.75%` on held-out test). Mann-Whitney U tests and Spearman correlations with `PPVT - PPV` establish that hybrid PV/T outperforms conventional PV primarily when the collector operates **cooler and with smaller collector-to-ambient temperature excess** under moderate irradiance and active fluid flow:
- **Collector thermal excess (`dT_fluid_amb`)**: median `1.938°C` when `PPVT > PPV` vs `4.031°C` when `PPVT <= PPV` (`p = 4.69e-88`, rank-biserial $r = -0.301$, Spearman $\rho = -0.3603$ with `PPVT - PPV`).
- **Fluid outlet temperature (`To`)**: median `28.625°C` vs `34.562°C` (`p = 7.23e-87`, $r = -0.299$, $\rho = -0.3476$).
- **Collector temperature rise (`dT_col = To - Ti`)**: median `1.750°C` vs `6.625°C` (`p = 3.46e-50`, $r = -0.225$, $\rho = -0.2564$). Crossover rate peaks at **`23.60%`** for $0 < \Delta T_{\text{col}} \le 5^\circ\text{C}$ ($n = 5,156$) versus `3.88%` for $5 < \Delta T_{\text{col}} \le 15^\circ\text{C}$ and `5.93%` for $\Delta T_{\text{col}} > 15^\circ\text{C}$.
- **Irradiance & mass flow rate**: Crossover peaks at moderate irradiance `200 < G <= 500 W/m^2` (**`22.15%`**, $n = 4,186$) versus `6.31%` at `(20, 200]` and `6.66%` at `(800, 1500]`, and increases under active flow `mdot > 0.02 kg/s` (**`17.43%`**, $n = 2,209$) versus `11.09%` at low flow and `10.07%` at zero flow.

### Table 5: Regime Classification (`PPVT > PPV`, Held-Out `95%` Block Bootstrap CIs & Rolling 5-Split Mean $\pm$ CI)

| Regime | Classifier | Held-Out ROC-AUC | Held-Out Balanced Acc. | Held-Out F1 (Min.) | Held-Out Macro-F1 | Rolling ROC-AUC | Rolling F1 (Min.) |
|---|---|---|---|---|---|---|---|
| `no_pv` (8) | Logistic Reg. | `0.8027` [`0.7598, 0.8744`] | `0.7561` [`0.7009, 0.8283`] | `0.4804` [`0.3713, 0.6370`] | `0.6737` [`0.6212, 0.7698`] | `0.7794 ± 0.0881` | `0.3488 ± 0.1801` |
| `no_pv` (8) | Random Forest | `0.8734` [`0.7981, 0.9094`] | `0.7532` [`0.6757, 0.8072`] | `0.5207` [`0.3705, 0.6477`] | `0.7121` [`0.6198, 0.7866`] | `0.8720 ± 0.0829` | `0.5186 ± 0.1436` |
| `no_pv` (8) | **XGBoost** | `0.8798` [`0.8107, 0.9138`] | `0.7640` [`0.6831, 0.8166`] | `0.5352` [`0.3820, 0.6540`] | `0.7207` [`0.6318, 0.7875`] | `0.8686 ± 0.0837` | `0.5199 ± 0.1346` |
| `with_pv` (9) | Logistic Reg. | `0.9183` [`0.8621, 0.9634`] | **`0.8798`** [`0.8367, 0.9208`] | `0.6733` [`0.5348, 0.8048`] | `0.8011` [`0.7248, 0.8801`] | **`0.9277 ± 0.0679`** | `0.6245 ± 0.1647` |
| `with_pv` (9) | Random Forest | `0.9107` [`0.8484, 0.9406`] | `0.7819` [`0.7077, 0.8310`] | `0.6010` [`0.4352, 0.7165`] | `0.7661` [`0.6750, 0.8301`] | `0.8978 ± 0.0717` | `0.5992 ± 0.1558` |
| `with_pv` (9) | **XGBoost** | **`0.9449`** [`0.9035, 0.9645`] | `0.8572` [`0.7901, 0.8972`] | **`0.7269`** [`0.5950, 0.8184`] | **`0.8402`** [`0.7652, 0.8888`] | `0.9201 ± 0.0837` | **`0.6699 ± 0.1817`** |

With-PV `XGBoost` reaches held-out `ROC-AUC = 0.9449`, `Precision = 0.6885`, `Recall = 0.7699`, `F1 = 0.7269`, and `Macro-F1 = 0.8402`, while `LogisticRegression` achieves strong balanced recall (`0.8753` held-out; rolling `ROC-AUC = 0.9277 ± 0.0679`). Even without `PPV`, `no_pv` `XGBoost` achieves `ROC-AUC = 0.8798` (`0.8686 ± 0.0837` rolling), though minority-class precision (`0.4531` held-out) reflects unmeasured module-level shading differences.

### Physical Interpretability & Residual Diagnostics
1. **Tree SHAP**:
   - In `cls_with_pv_xgb`, the dominant drivers are `G` (`mean|SHAP| = 1.7928`, $\rho(x, \text{SHAP}) = +0.9052$), `To` (`0.8851`, $\rho = -0.8068$), `PPV` (`0.8504`, $\rho = -0.8395$), `Tres` (`0.4109`, $\rho = -0.0993$), `Tboiler` (`0.4028`, $\rho = +0.4929$), `Ti` (`0.2855`, $\rho = -0.5345$), and `Tamb` (`0.2357`, $\rho = -0.8837$). Higher `To`, `Ti`, and `Tamb` monotonically lower log-odds of `PPVT > PPV`—consistent with silicon PV temperature derating—while higher `G` relative to `PPV` identifies cooler PV/T efficiency advantage.
   - In `cls_no_pv_xgb`, `G` (`1.1115`, $\rho = +0.8505$) and `To` (`0.9114`, $\rho = -0.8316$) drive the boundary in the exact same physical directions.
   - In `reg_with_pv_xgb`, `PPV` (`62.58 W`, $\rho = +0.9940$) and `G` (`26.93 W`, $\rho = +0.9691$) dominate, while in `reg_no_pv_xgb`, `G` (`76.34 W`), `Tamb` (`10.46 W`), and `To` (`5.69 W`) show positive correlations with SHAP because without `PPV`, ambient and outlet temperatures act as irradiance/diurnal proxies.
2. **PDP / ICE**: In `reg_with_pv_xgb`, `PPV` (`pdp_range = 239.28 W`, $\Delta = +239.28$ W, centered ICE `std = 26.79 W`) and `G` (`92.73 W`, $\Delta = +71.86$ W, centered ICE `std = 18.18 W`) show strong positive responses with substantial ICE spread indicating interaction with thermal state, whereas thermal sensors span narrower conditional PDP ranges (`1.62–2.59 W`).
3. **Residual Diagnostics (Held-Out Test)**:
   - **Persistence (`PPVT - PPV`)**: Negative bias (`-4.209 W`), `std = 10.435 W`, positive skew (`+3.209`), kurtosis (`+11.544`), strong lag-1 ACF (`0.964`), and strong negative correlation with `dT_fluid_amb` ($\rho = -0.5834$), `To` ($\rho = -0.5002$), and `pv_pair_imbalance` ($r = +0.5511$). Persistence systematically overpredicts `PPVT` when collector fluid heats above ambient and misses partial shading events across PV1/PV2.
   - **`with_pv` XGBoost**: Reduces bias to `-1.183 W`, `std` to `8.211 W`, lag-1 ACF to `0.675`, and halves thermal residual correlation (`dT_fluid_amb` $\rho = -0.2606$, `To` $\rho = -0.2295$), leaving residual `acf_lag60 = 0.231`, negative skewness (`-5.464`), and high kurtosis (`+59.648`) driven by rare transient shading/cloud-edge decoupling and unmodeled tank thermal inertia (`Tboiler` $\rho = -0.2944$).
   - **`no_pv` RF**: Large negative bias (`-9.257 W`), `std = 46.670 W`, skew `-4.213`, and `acf_lag60 = 0.390`, reflecting sustained overprediction when `G` is high but actual module generation drops under shading or non-uniform sky conditions.

---

## 6. Limitations
1. **Short campaign span (`21` daytime days, autumn)**: Boiler/reservoir thermal conditions drift slowly across three weeks; models without `PPV` or models relying on raw tank temperatures (`Tboiler`, `Tres`) exhibit high cross-split variance (`±26 W` for `no_pv`).
2. **Unmeasured module-level shading and cell temperature**: Neither direct PV cell temperature nor diffuse/POA irradiance decomposition is logged; large residual kurtosis (`+59.65`) and correlation of persistence residuals with `|PPV1 - PPV2|` (`r = +0.5511`) indicate transient partial shading not captured by the single pyranometer `G`.
3. **Held-out CI sensitivity to block length**: While `with_pv` XGBoost beats persistence on all 5 rolling splits and at `B=30`, its 5-day held-out $\Delta$RMSE 95% CI slightly spans zero at `B=60` (`[-6.136, +0.599] W`) because multi-hour afternoon transients reduce effective independent degrees of freedom within a 5-day test window.
