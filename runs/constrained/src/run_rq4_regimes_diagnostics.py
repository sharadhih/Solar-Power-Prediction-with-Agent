"""Stage 2 (Part 4): RQ4 Operating regimes, classification, SHAP/PDP, and residual diagnostics."""
from __future__ import annotations

import json
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.inspection import partial_dependence
from common import (
    ALL_FEATURES,
    CACHE_DIR,
    ENV_FEATURES,
    build_classifier,
    build_regressor,
    classification_metrics,
    get_canonical_splits,
    get_rolling_splits,
    load_clean_data,
    multi_split_summary,
)


def summarize_regime_conditions(df: pd.DataFrame) -> dict:
    """Compare physical sensor distributions when PPVT > PPV vs PPVT <= PPV."""
    work = df.copy()
    work["dT_out_in"] = work["To"] - work["Ti"]
    work["dT_in_amb"] = work["Ti"] - work["Tamb"]
    work["dT_boiler_amb"] = work["Tboiler"] - work["Tamb"]

    pos = work[work["regime_gt"] == 1]
    neg = work[work["regime_gt"] == 0]

    vars_to_check = ALL_FEATURES + ["PPVT", "dT_out_in", "dT_in_amb", "dT_boiler_amb"]
    feature_stats = {}
    for col in vars_to_check:
        a = pos[col].to_numpy()
        b = neg[col].to_numpy()
        u_stat, p_val = stats.mannwhitneyu(a, b, alternative="two-sided")
        feature_stats[col] = {
            "gt_median": float(np.median(a)),
            "gt_iqr": [float(np.percentile(a, 25)), float(np.percentile(a, 75))],
            "gt_mean": float(np.mean(a)),
            "le_median": float(np.median(b)),
            "le_iqr": [float(np.percentile(b, 25)), float(np.percentile(b, 75))],
            "le_mean": float(np.mean(b)),
            "median_diff": float(np.median(a) - np.median(b)),
            "mean_diff": float(np.mean(a) - np.mean(b)),
            "mannwhitney_u": float(u_stat),
            "p_value": float(p_val),
        }

    # Binned regime occurrence rates
    bins_summary = {}
    g_bins = pd.cut(work["G"], bins=[20, 200, 500, 800, 1500], include_lowest=True)
    bins_summary["by_G"] = {
        str(k): {"n": int(len(g)), "rate": float(g["regime_gt"].mean())}
        for k, g in work.groupby(g_bins, observed=False)
    }
    mdot_bins = pd.cut(work["m_dot"], bins=[-0.001, 0.0001, 0.02, 0.07], labels=["zero_flow", "low_flow", "active_flow"])
    bins_summary["by_m_dot"] = {
        str(k): {"n": int(len(g)), "rate": float(g["regime_gt"].mean())}
        for k, g in work.groupby(mdot_bins, observed=False)
    }
    dt_bins = pd.cut(work["dT_out_in"], bins=[-50, 0, 5, 15, 100])
    bins_summary["by_To_minus_Ti"] = {
        str(k): {"n": int(len(g)), "rate": float(g["regime_gt"].mean())}
        for k, g in work.groupby(dt_bins, observed=False)
    }
    tamb_bins = pd.cut(work["Tamb"], bins=[15, 24, 28, 40])
    bins_summary["by_Tamb"] = {
        str(k): {"n": int(len(g)), "rate": float(g["regime_gt"].mean())}
        for k, g in work.groupby(tamb_bins, observed=False)
    }

    return {
        "overall_daytime_n": int(len(work)),
        "overall_positive_n": int(len(pos)),
        "overall_positive_rate": float(len(pos) / len(work)),
        "feature_comparisons": feature_stats,
        "binned_rates": bins_summary,
    }


def evaluate_classifiers(df: pd.DataFrame, tuning: dict) -> dict:
    can = get_canonical_splits(df)
    roll = get_rolling_splits(df)
    tr, va, te = can["train"], can["val"], can["test"]
    y_tr = tr["regime_gt"].to_numpy()
    y_va = va["regime_gt"].to_numpy()
    y_te = te["regime_gt"].to_numpy()
    spw_can = float((y_tr == 0).sum() / (y_tr == 1).sum())

    clf_out = {}
    for regime_name, feats in [("env_only", ENV_FEATURES), ("with_ppv", ALL_FEATURES)]:
        X_tr, X_va, X_te = tr[feats].to_numpy(), va[feats].to_numpy(), te[feats].to_numpy()
        for arch in ["logreg", "rf", "xgb"]:
            key = f"{arch}_{regime_name}"
            params = tuning["classification"][regime_name][arch]["best_params"]
            clf = build_classifier(arch, params, scale_pos_weight=spw_can)
            clf.fit(X_tr, y_tr)

            p_va = clf.predict_proba(X_va)[:, 1]
            p_te = clf.predict_proba(X_te)[:, 1]
            m_va = classification_metrics(y_va, (p_va >= 0.5).astype(int), p_va)
            m_te = classification_metrics(y_te, (p_te >= 0.5).astype(int), p_te)

            # Rolling 5 splits
            roll_metrics = {k: [] for k in ["balanced_accuracy", "roc_auc", "precision", "recall", "f1", "macro_f1"]}
            for sp in roll:
                yr_tr = sp["train"]["regime_gt"].to_numpy()
                yr_te = sp["test"]["regime_gt"].to_numpy()
                spw_sp = float((yr_tr == 0).sum() / max(1, (yr_tr == 1).sum()))
                c_sp = build_classifier(arch, params, scale_pos_weight=spw_sp)
                c_sp.fit(sp["train"][feats].to_numpy(), yr_tr)
                pr_te = c_sp.predict_proba(sp["test"][feats].to_numpy())[:, 1]
                mr = classification_metrics(yr_te, (pr_te >= 0.5).astype(int), pr_te)
                for k in roll_metrics:
                    roll_metrics[k].append(mr[k])

            clf_out[key] = {
                "architecture": arch,
                "feature_set": regime_name,
                "params": params,
                "canonical_val": m_va,
                "canonical_test": m_te,
                "rolling_5splits": {k: multi_split_summary(v) for k, v in roll_metrics.items()},
            }
            print(
                f"RQ4 clf {key:15s}: test bAcc={m_te['balanced_accuracy']:.4f}, AUC={m_te['roc_auc']:.4f}, "
                f"F1={m_te['f1']:.4f} | roll bAcc={clf_out[key]['rolling_5splits']['balanced_accuracy']['mean']:.4f}"
            )
    return clf_out


def compute_diagnostics(df: pd.DataFrame, tuning: dict) -> dict:
    can = get_canonical_splits(df)
    tr, te = can["train"], can["test"]
    y_tr, y_te = tr["PPVT"].to_numpy(), te["PPVT"].to_numpy()

    # Best regression models per regime on canonical Val
    best_arch_env = min(
        ["ridge", "rf", "xgb"],
        key=lambda a: tuning["regression"]["env_only"][a]["val_metrics"]["rmse"],
    )
    best_arch_ppv = min(
        ["ridge", "rf", "xgb"],
        key=lambda a: tuning["regression"]["with_ppv"][a]["val_metrics"]["rmse"],
    )
    best_tree_env = min(
        ["rf", "xgb"],
        key=lambda a: tuning["regression"]["env_only"][a]["val_metrics"]["rmse"],
    )
    best_tree_ppv = min(
        ["rf", "xgb"],
        key=lambda a: tuning["regression"]["with_ppv"][a]["val_metrics"]["rmse"],
    )

    diag = {"shap_available": False, "shap_summaries": {}, "pdp_ice_summaries": {}, "residuals": {}}

    # SHAP check
    try:
        import shap
        diag["shap_available"] = True
        shap_installed = True
    except Exception as exc:
        diag["shap_error"] = str(exc)
        shap_installed = False

    # Fit best models and compute diagnostics
    fitted = {}
    for label, arch, feats, regime_name in [
        ("best_env", best_arch_env, ENV_FEATURES, "env_only"),
        ("best_with_ppv", best_arch_ppv, ALL_FEATURES, "with_ppv"),
    ]:
        params = tuning["regression"][regime_name][arch]["best_params"]
        model = build_regressor(arch, params)
        model.fit(tr[feats].to_numpy(), y_tr)
        fitted[label] = (model, feats, arch)
        pred_te = model.predict(te[feats].to_numpy())
        res = y_te - pred_te

        # Residual correlations with all 9 sensors
        corr_sensors = {}
        for col in ALL_FEATURES:
            x = te[col].to_numpy()
            pr, pp = stats.pearsonr(res, x)
            sr, sp = stats.spearmanr(res, x)
            corr_sensors[col] = {
                "pearson_r": float(pr),
                "pearson_p": float(pp),
                "spearman_rho": float(sr),
                "spearman_p": float(sp),
            }

        res_series = pd.Series(res)
        acf = {f"lag_{lag}": float(res_series.autocorr(lag)) for lag in [1, 5, 15, 30, 60]}
        diag["residuals"][f"{arch}_{regime_name}"] = {
            "bias_mean": float(np.mean(res)),
            "std": float(np.std(res, ddof=1)),
            "mae": float(np.mean(np.abs(res))),
            "rmse": float(np.sqrt(np.mean(res ** 2))),
            "skewness": float(stats.skew(res)),
            "excess_kurtosis": float(stats.kurtosis(res)),
            "autocorr": acf,
            "sensor_correlations": corr_sensors,
        }

    # Baseline residuals
    res_base = y_te - te["PPV"].to_numpy()
    res_base_s = pd.Series(res_base)
    diag["residuals"]["persistence_ppv"] = {
        "bias_mean": float(np.mean(res_base)),
        "std": float(np.std(res_base, ddof=1)),
        "mae": float(np.mean(np.abs(res_base))),
        "rmse": float(np.sqrt(np.mean(res_base ** 2))),
        "skewness": float(stats.skew(res_base)),
        "excess_kurtosis": float(stats.kurtosis(res_base)),
        "autocorr": {f"lag_{lag}": float(res_base_s.autocorr(lag)) for lag in [1, 5, 15, 30, 60]},
        "sensor_correlations": {
            col: {
                "pearson_r": float(stats.pearsonr(res_base, te[col].to_numpy())[0]),
                "spearman_rho": float(stats.spearmanr(res_base, te[col].to_numpy())[0]),
            }
            for col in ALL_FEATURES
        },
    }

    # Tree SHAP on best tree models (env_only and with_ppv)
    if shap_installed:
        for regime_name, arch, feats in [
            ("env_only", best_tree_env, ENV_FEATURES),
            ("with_ppv", best_tree_ppv, ALL_FEATURES),
        ]:
            params = tuning["regression"][regime_name][arch]["best_params"]
            tmodel = build_regressor(arch, params)
            tmodel.fit(tr[feats].to_numpy(), y_tr)
            X_te = te[feats].to_numpy()
            explainer = shap.TreeExplainer(tmodel)
            sv = explainer.shap_values(X_te)
            sv = np.asarray(sv)
            summary = {}
            for i, col in enumerate(feats):
                mean_abs = float(np.mean(np.abs(sv[:, i])))
                rho, pval = stats.spearmanr(X_te[:, i], sv[:, i])
                summary[col] = {
                    "mean_abs_shap": mean_abs,
                    "spearman_feature_vs_shap": float(rho) if np.isfinite(rho) else 0.0,
                    "p_value": float(pval) if np.isfinite(pval) else 1.0,
                }
            diag["shap_summaries"][f"{arch}_{regime_name}"] = dict(
                sorted(summary.items(), key=lambda kv: kv[1]["mean_abs_shap"], reverse=True)
            )
            print(f"Computed TreeSHAP for {arch}_{regime_name}")

    # PDP + ICE summaries on canonical Test for best env_only and best with_ppv models
    for label, (model, feats, arch) in fitted.items():
        X_te = te[feats].to_numpy()
        pdp_dict = {}
        for i, col in enumerate(feats):
            res_pdp = partial_dependence(
                model,
                X_te,
                features=[i],
                grid_resolution=20,
                kind="both",
            )
            grid = res_pdp["grid_values"][0]
            avg = res_pdp["average"][0]
            indiv = res_pdp["individual"][0]  # shape (n_samples, n_grid)
            rho, _ = stats.spearmanr(grid, avg)
            pdp_dict[col] = {
                "grid_min": float(grid[0]),
                "grid_max": float(grid[-1]),
                "pdp_min": float(np.min(avg)),
                "pdp_max": float(np.max(avg)),
                "pdp_span": float(np.max(avg) - np.min(avg)),
                "pdp_start": float(avg[0]),
                "pdp_end": float(avg[-1]),
                "pdp_net_change": float(avg[-1] - avg[0]),
                "spearman_trend": float(rho) if np.isfinite(rho) else 0.0,
                "ice_std_mean": float(np.mean(np.std(indiv, axis=0))),
            }
        diag["pdp_ice_summaries"][f"{arch}_{label}"] = pdp_dict
        print(f"Computed PDP/ICE for {arch}_{label}")

    return diag


def main() -> None:
    df = load_clean_data()
    tuning = json.loads((CACHE_DIR / "tuning.json").read_text())

    regime_stats = summarize_regime_conditions(df)
    clf_results = evaluate_classifiers(df, tuning)
    diagnostics = compute_diagnostics(df, tuning)

    out = {
        "regime_conditions": regime_stats,
        "classifiers": clf_results,
        "diagnostics": diagnostics,
    }
    (CACHE_DIR / "rq4.json").write_text(json.dumps(out, indent=2))
    print("Saved cache/rq4.json")


if __name__ == "__main__":
    main()
