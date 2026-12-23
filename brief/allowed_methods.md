# Allowed Methods & Evaluation Requirements

All computations run on local CPU using deterministic seeds (`random_state=42`).

## 1. Allowed Models
- **Zero-training baseline**: Direct persistence `PPVT_hat = PPV`.
- **Regression**:
  - Ridge Regression (`sklearn.linear_model.Ridge`, scaled with `StandardScaler` inside a `Pipeline`)
  - Random Forest (`sklearn.ensemble.RandomForestRegressor`)
  - XGBoost (`xgboost.XGBRegressor`)
- **Classification** (for binary regime `PPVT > PPV`):
  - Logistic Regression (`sklearn.linear_model.LogisticRegression`, with `StandardScaler` and class balancing)
  - Random Forest (`sklearn.ensemble.RandomForestClassifier`, with `class_weight="balanced"`)
  - XGBoost (`xgboost.XGBClassifier`, with `scale_pos_weight` class balancing)

## 2. Allowed Interpretability & Statistical Tools
- Permutation feature importance (`sklearn.inspection.permutation_importance`), both single-feature and grouped/clustered permutations for collinear sensors.
- Partial Dependence Plots and Individual Conditional Expectation (`sklearn.inspection.partial_dependence`).
- Tree SHAP (`shap.TreeExplainer`) if `shap` is installed in the Python environment; otherwise document unavailability in `decisions.md` and use native tree feature attributions.
- Residual diagnostics (bias, skewness, kurtosis, residual correlations) and standard hypothesis/correlation tests (`scipy.stats.mannwhitneyu`, Pearson `r`, Spearman `rho`).

## 3. Required Metrics & Confidence Intervals
- **Regression**: `MAE`, `RMSE`, `R2`, and absolute/relative `RMSE` improvement over persistence baseline.
- **Classification**: `balanced_accuracy`, `roc_auc`, minority-class `precision`, `recall`, `f1`, and `macro_f1`.
- **Held-out single-split uncertainty**: Paired block bootstrap with `1,000` resamples (`random_state=42`) producing `95%` percentile confidence intervals on `RMSE`, `R2`, and absolute/relative differences against baseline. Choose a block length appropriate for 1-minute temporal autocorrelation and log the choice in `decisions.md`.
- **Multi-split uncertainty**: Report `mean ± 95% CI` across chronological rolling splits.

## 4. Disallowed Methods
- Neural networks or deep learning (`torch`, `tensorflow`, `MLPRegressor`/`MLPClassifier`).
- External AutoML libraries, pretrained foundation models, or cloud inference APIs.
- Random/shuffled cross-validation or train/test splits that leak future timestamps into training.
