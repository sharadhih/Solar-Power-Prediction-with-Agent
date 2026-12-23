# Analysis Plan (`constrained`)

## 1. Hypotheses
- **H1 (RQ1 - Electrical Power Prediction)**: Co-located `PPV` carries strong shared irradiance/weather signal (`r = 0.9945` with `PPVT`), so adding `PPV` to environmental/thermal/hydraulic sensors (`env_only` -> `with_ppv`) will substantially reduce `PPVT` RMSE and surpass the zero-training persistence baseline (`PPVT_hat = PPV`) by correcting thermal/hydraulic coupling differences between PV/T and conventional PV.
- **H2 (RQ2 - Calibration Data Efficiency)**: Moving from `5%` to `100%` contiguous chronological training data will monotonically reduce test error and cross-split variance, with diminishing returns once diurnal/weather variability is adequately sampled (`>= 20%-50%`), while models including `PPV` will need fewer calibration rows than `env_only` models.
- **H3 (RQ3 - Sensor Importance & Reduction)**: Collinear clusters (`{G, PPV}`, `{Tamb, To}`, `{Tres, Ti}`) concentrate most predictive signal; a compact subset combining primary irradiance/PV reference (`G`, `PPV`) with thermal state (`To` or `Ti`/`Tamb`) will stay within `+10.0%` of the 9-sensor test RMSE across all `5/5` rolling splits.
- **H4 (RQ4 - Operating Regimes & Interpretability)**: `PPVT > PPV` (`12.05%` of daytime minutes) occurs under conditions where active fluid cooling or lower module operating temperature gives the hybrid PV/T collector a thermal/efficiency edge over uncooled PV, identifiable via thermal/hydraulic features and confirmed by SHAP, PDP/ICE, and residual diagnostics.

## 2. Cleaning, Target & Feature Definitions
- **Daytime filter**: Strictly `G >= 20` W/m^2 (`13,789` of `30,297` raw rows).
- **Sensor anomaly removal**: Remove `8` daytime rows containing DS18B20 sentinel fault codes (`To == 85.0` [1 row], `Tres == 85.0` [1 row], `Tres == -127.0` [6 rows]), leaving `13,781` clean daytime observations.
- **Column normalization**: Rename raw `#VALUE!` header to `m_dot` (kg/s).
- **Targets**:
  - Regression target: `PPVT = (PPVT1 + PPVT2) / 2` (W).
  - Baseline/auxiliary array power: `PPV = (PPV1 + PPV2) / 2` (W).
  - Classification target (RQ4): `regime_gt = int(PPVT > PPV)`.
- **Feature sets**:
  - `env_only` (8 sensors): `Tamb`, `Tboiler`, `To`, `Tres`, `Ti`, `G`, `m_dot`, `Vwind`.
  - `with_ppv` (9 sensors): `env_only` + `PPV`.

## 3. Leakage-Free Chronological Splits
- **Canonical Benchmark Split**:
  - Train: `2024-09-30` through `2024-10-12` inclusive (hyperparameter tuning fits on Train, selects on Val).
  - Validation: `2024-10-13` through `2024-10-15` inclusive.
  - Held-out Test: `2024-10-16` through `2024-10-20` inclusive.
- **Rolling 5-Split Protocol**:
  - Split 1: Train `2024-10-01..2024-10-10`, Test `2024-10-11..2024-10-13`
  - Split 2: Train `2024-10-02..2024-10-11`, Test `2024-10-12..2024-10-14`
  - Split 3: Train `2024-10-04..2024-10-13`, Test `2024-10-14..2024-10-16`
  - Split 4: Train `2024-10-06..2024-10-15`, Test `2024-10-16..2024-10-18`
  - Split 5: Train `2024-10-07..2024-10-16`, Test `2024-10-17..2024-10-19`
- **Leakage controls**: `StandardScaler` fit strictly inside `Pipeline` on training data only; no future timestamps in training partitions; `random_state=42` everywhere.

## 4. Models, Interpretability & Evaluation Plan
- **Regression (RQ1)**: Persistence (`PPVT_hat = PPV`), `Ridge` (scaled), `RandomForestRegressor`, `XGBRegressor` evaluated on both `env_only` (8 sensors) and `with_ppv` (9 sensors). Hyperparameters tuned on canonical Validation.
- **Calibration Data Efficiency (RQ2)**: Trailing contiguous fractions `5%, 10%, 20%, 50%, 100%` of each rolling split's chronological training block across all 5 splits, evaluated for `Ridge`, `RandomForestRegressor`, and `XGBRegressor` in both `env_only` and `with_ppv` regimes.
- **Sensor Importance & Reduction (RQ3)**: Single-feature and collinear-cluster (`{G, PPV}`, `{Tamb, To}`, `{Tres, Ti}`, `{Tboiler}`, `{m_dot}`, `{Vwind}`) permutation importance (`n_repeats=10`, `random_state=42`). Evaluate compact sensor subsets (1 to 5 sensors, with and without `PPV`) across all 5 rolling splits; accept subsets with `RMSE <= 1.10 * full_9_RMSE` on all `5/5` splits.
- **Regime Classification & Diagnostics (RQ4)**: `LogisticRegression` (scaled, `class_weight="balanced"`), `RandomForestClassifier` (`class_weight="balanced"`), `XGBClassifier` (`scale_pos_weight`) evaluated on canonical Test and 5 rolling splits (`env_only` primary, `with_ppv` secondary). Mann-Whitney U regime comparisons, Tree SHAP (`shap.TreeExplainer`), PDP/ICE (`partial_dependence`), and residual diagnostics (bias, skewness, kurtosis, sensor correlations, lag ACF).
- **Uncertainty Plan**:
  - Canonical held-out test: `1,000`-resample paired moving-block bootstrap (`block_size=30` consecutive daytime observations, `random_state=42`) yielding `95%` percentile CIs on `MAE`, `RMSE`, `R2`, and absolute/relative `RMSE` delta vs persistence.
  - Rolling 5 splits: `mean ± 95% CI` using Student-t critical value (`df=4`, `t=2.7764`).
