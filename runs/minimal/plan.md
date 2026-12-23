# Analysis Plan (`minimal`)

## 1. Hypotheses
- **H1 (RQ1)**: Co-located `PPV` provides strong persistence predictive power (`RMSE ≈ 12.2 W`), because PV and PV/T share the same irradiance and ambient environment. Environmental, thermal, and hydraulic inputs alone (`8` sensors) can achieve competitive accuracy using nonlinear models (`XGBRegressor`, `RandomForestRegressor`) due to irradiance-temperature interactions, while combining `PPV` with thermal/hydraulic sensors (`9` sensors) will significantly outperform the zero-training persistence baseline (`PPVT_hat = PPV`) by capturing thermal cooling/heating differences between PV/T and conventional PV.
- **H2 (RQ2)**: Models trained on `< 1` full diurnal cycle (`5%`–`10%` of early training data) will exhibit high error and high split-to-split variance because thermal reservoir/boiler and irradiance distributions are not yet covered. Error will stabilize once training spans multiple full days (`20%`–`50%`), with diminishing returns from `50%` to `100%`, and `with_pv` models will saturate faster than `no_pv` models.
- **H3 (RQ3)**: `G` and `PPV` carry the primary radiative signal (heavily collinear, `r = 0.950`), while `Tamb`, `To`, and `Ti` form a collinear thermal cluster (`r = 0.66–0.92`). A compact 2–4 sensor subset pairing `PPV` (or `G`) with outlet/inlet/ambient thermal state (`To`, `Ti`, `Tamb`, or `mdot`) will stay within `+10.0%` test RMSE of the full 9-sensor model consistently across chronological rolling splits.
- **H4 (RQ4)**: `PPVT > PPV` (`12.05%` of clean daytime observations) occurs when the PV/T collector operates cooler than conventional PV or receives effective fluid heat extraction (higher `G`, active/moderate `mdot` or favorable `To - Ti` / `Ti - Tamb` regimes, and specific solar/thermal states). Classifiers using `with_pv` and `no_pv` inputs will achieve meaningful discrimination (`ROC-AUC > 0.75`), and SHAP/PDP directions will align with PV thermal derating physics (negative effect of higher cell/fluid temperature at fixed `G` or `PPV`, positive effect of `G` and `PPV`).

## 2. Data Cleaning & Filtering Rules
1. Rename raw column `#VALUE!` to `mdot` (fluid mass flow rate, kg/s).
2. Parse timestamps from `Day + " " + Time` (30,297 rows, `2024-09-29 23:22:01` to `2024-10-20 20:21:44`, 0 parse failures, monotonic, 0 duplicates).
3. Compute targets: `PPV = (PPV1 + PPV2) / 2` and `PPVT = (PPVT1 + PPVT2) / 2`.
4. **DS18B20 sensor fault removal**: Drop the `8` rows exhibiting known DS18B20 read-error codes (`Tres <= -100`, 6 rows at `-127.0°C` on `2024-10-02`; `Tres == 85.0°C`, 1 row; `To == 85.0°C`, 1 row), leaving `30,289` valid rows.
5. **Active daytime filter (`G > 20 W/m^2`)**: Exclude `16,508` nighttime/twilight rows (`G <= 20 W/m^2`, where `PPVT > PPV` occurs 0 times below `G = 10` and power is predominantly zero). On `G > 20 W/m^2`, `100.0%` of observations have `PPVT > 0` and `PPV > 0`, yielding `13,781` clean active daytime observations across `21` full calendar days (`2024-09-30` to `2024-10-20`).

## 3. Feature Regimes & Leakage Prevention
- **Excluded leakage columns**: `I1, I2, V1, V2, PPV1, PPV2, I3, I4, V3, V4, PPVT1, PPVT2` (except `PPV = (PPV1 + PPV2)/2` in `with_pv` and persistence baseline).
- **Regime 1 (`no_pv`, 8 sensors)**: `Tamb, Tboiler, To, Tres, Ti, G, mdot, Vwind`.
- **Regime 2 (`with_pv`, 9 sensors)**: `Tamb, Tboiler, To, Tres, Ti, G, mdot, Vwind, PPV`.
- **Physics-engineered feature variant (`*_eng`)**: Evaluated separately on validation/test alongside raw sensor sets:
  - `dT_col = To - Ti` (collector temperature rise)
  - `T_fluid_mean = 0.5 * (To + Ti)` (absorber/fluid mean temperature proxy)
  - `dT_fluid_amb = T_fluid_mean - Tamb` (collector excess temperature)
  - `q_thermal = mdot * (To - Ti)` (thermal heat extraction proxy)
  - `G_x_dT25 = G * (T_fluid_mean - 25.0)` (irradiance × cell-temp deviation interaction)
- All scalers (`StandardScaler`) and `XGBClassifier` `scale_pos_weight` are fitted strictly inside training partitions.

## 4. Chronological Split Design
All splits align strictly on calendar-day boundaries so no day is split across partitions (`max(train_dt) < min(test_dt)`).
- **Primary Held-Out Split**:
  - `Train`: `2024-09-30` to `2024-10-12` (13 days, `~8,430` clean rows)
  - `Validation`: `2024-10-13` to `2024-10-15` (3 days, `~1,983` clean rows) — used solely for hyperparameter tuning and sensor-subset screening.
  - `Refit Train+Val`: `2024-09-30` to `2024-10-15` (16 days, `~10,412` clean rows) — refitted with selected hyperparameters and evaluated once on `Test`.
  - `Test`: `2024-10-16` to `2024-10-20` (5 days, `~3,369` clean rows).
- **Multi-Split Rolling Evaluation (5 expanding chronological splits, 3-day test windows)**:
  - Split 1: Train Days 1–6 (`09-30..10-05`), Test Days 7–9 (`10-06..10-08`)
  - Split 2: Train Days 1–9 (`09-30..10-08`), Test Days 10–12 (`10-09..10-11`)
  - Split 3: Train Days 1–12 (`09-30..10-11`), Test Days 13–15 (`10-12..10-14`)
  - Split 4: Train Days 1–15 (`09-30..10-14`), Test Days 16–18 (`10-15..10-17`)
  - Split 5: Train Days 1–18 (`09-30..10-17`), Test Days 19–21 (`10-18..10-20`)

## 5. Models & Hyperparameter Grid (Validation-Tuned, `random_state=42`)
- **Zero-training baseline**: `PPVT_hat = PPV`
- **Regression**: `Ridge` (Pipeline with `StandardScaler`, `alpha` grid `[0.1, 1.0, 10.0, 100.0, 1000.0]`), `RandomForestRegressor` (`n_estimators=200`, `max_depth` in `[8, 14, None]`, `min_samples_leaf` in `[2, 5, 15]`), `XGBRegressor` (`n_estimators` in `[200, 400]`, `max_depth` in `[3, 5, 7]`, `learning_rate` in `[0.03, 0.08]`, `subsample=0.8`, `colsample_bytree=0.8`, `reg_lambda` in `[1.0, 5.0]`).
- **Classification (`y = 1[PPVT > PPV]`)**: `LogisticRegression` (`StandardScaler`, `class_weight="balanced"`, `C` in `[0.1, 1.0, 10.0]`), `RandomForestClassifier` (`class_weight="balanced"`, `n_estimators=200`, `max_depth` in `[6, 10, 16]`, `min_samples_leaf` in `[5, 15]`), `XGBClassifier` (`scale_pos_weight = n_neg_train / n_pos_train`, `n_estimators` in `[200, 400]`, `max_depth` in `[3, 5]`, `learning_rate` in `[0.03, 0.08]`, `subsample=0.8`, `colsample_bytree=0.8`).

## 6. Uncertainty, Data Efficiency, Sensor Reduction & Diagnostics Plan
- **Held-out CIs**: Paired block bootstrap (`1,000` resamples, `random_state=42`) using same-day contiguous blocks of length `B = 60` observations (~1 hour; justified by persistence residual lag-60 ACF decaying to `0.035`), reporting `95%` percentile CIs on `RMSE`, `R2`, `MAE`, classification metrics, and absolute/relative `RMSE` differences vs persistence baseline. Also run sensitivity check at `B=30` and `B=120`.
- **Multi-split CIs**: Report `mean ± t_{0.975, df=4} * sd / sqrt(5)` across the 5 rolling splits.
- **RQ2 (Data Efficiency)**: Train tuned models on contiguous training prefixes (`5%`, `10%`, `20%`, `50%`, `100%`) across all 5 rolling splits and on the held-out split; also check trailing contiguous windows (`[-k:]`) as a recency diagnostic.
- **RQ3 (Sensor Reduction)**: Compute Spearman/Pearson correlation clustering, single-feature and cluster-grouped permutation importance on Validation (`n_repeats=10`, `random_state=42`), and test compact 1–5 sensor subsets across all 5 rolling splits and held-out Test against the `+10.0%` RMSE threshold relative to the full 9-sensor model.
- **RQ4 (Interpretability & Diagnostics)**: Compare operating regimes with `mannwhitneyu` and Spearman `rho`; run `shap.TreeExplainer` and `partial_dependence` (PDP + ICE spread) on best regression & classification tree models; inspect residual bias, skewness, kurtosis, lag ACF, and residual correlations against all sensors.
