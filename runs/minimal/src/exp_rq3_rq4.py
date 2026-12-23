"""Stage 2 experiments for RQ3 (Sensor Reduction) and RQ4 (Regime & Interpretability)."""

from __future__ import annotations

import itertools
import numpy as np
import pandas as pd
import shap
from scipy import stats
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.inspection import partial_dependence, permutation_importance

from common import (
    NO_PV_SENSORS,
    PRIMARY_HELDOUT_SPLIT,
    PRIMARY_TUNE_SPLIT,
    RANDOM_STATE,
    ROLLING_SPLITS,
    WITH_PV_SENSORS,
    build_classifier,
    build_regressor,
    compute_cls_metrics,
    compute_reg_metrics,
    paired_block_bootstrap,
    slice_split,
    summarize_rolling,
)


CLS_PARAM_GRID = {
    "logreg": [{"C": c} for c in [0.1, 1.0, 10.0]],
    "rf": [
        {"n_estimators": 200, "max_depth": d, "min_samples_leaf": l}
        for d, l in itertools.product([6, 10, 16], [5, 15])
    ],
    "xgb": [
        {
            "n_estimators": n,
            "max_depth": d,
            "learning_rate": lr,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
        }
        for n, d, lr in itertools.product([200, 400], [3, 5], [0.03, 0.08])
    ],
}

CANDIDATE_SUBSETS = {
    "full_9": WITH_PV_SENSORS,
    "no_pv_8": NO_PV_SENSORS,
    # With-PV compact subsets (1 to 5 sensors)
    "pv_only_1": ["PPV"],
    "pv_to_2": ["PPV", "To"],
    "pv_ti_2": ["PPV", "Ti"],
    "pv_tamb_2": ["PPV", "Tamb"],
    "pv_g_2": ["PPV", "G"],
    "pv_mdot_2": ["PPV", "mdot"],
    "pv_to_ti_3": ["PPV", "To", "Ti"],
    "pv_to_tamb_3": ["PPV", "To", "Tamb"],
    "pv_g_to_3": ["PPV", "G", "To"],
    "pv_to_ti_mdot_4": ["PPV", "To", "Ti", "mdot"],
    "pv_g_to_ti_4": ["PPV", "G", "To", "Ti"],
    "pv_g_to_tamb_mdot_5": ["PPV", "G", "To", "Tamb", "mdot"],
    # No-PV compact subsets (1 to 5 sensors)
    "g_only_1": ["G"],
    "g_to_2": ["G", "To"],
    "g_tamb_2": ["G", "Tamb"],
    "g_to_ti_3": ["G", "To", "Ti"],
    "g_to_tamb_3": ["G", "To", "Tamb"],
    "g_to_ti_mdot_4": ["G", "To", "Ti", "mdot"],
    "g_to_ti_tamb_mdot_5": ["G", "To", "Ti", "Tamb", "mdot"],
}


def grouped_permutation_importance(
    model: object,
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    clusters: dict[str, list[str]],
    n_repeats: int = 10,
    seed: int = RANDOM_STATE,
) -> dict:
    """Measure RMSE increase when permuting each collinear sensor cluster jointly."""
    rng = np.random.RandomState(seed)
    base_pred = model.predict(X)
    base_rmse = float(np.sqrt(np.mean((y - base_pred) ** 2)))
    name_to_idx = {name: i for i, name in enumerate(feature_names)}

    out: dict[str, dict] = {}
    for cname, cols in clusters.items():
        idxs = [name_to_idx[c] for c in cols if c in name_to_idx]
        if not idxs:
            continue
        increases = []
        for _ in range(n_repeats):
            X_perm = X.copy()
            perm = rng.permutation(len(X))
            for i in idxs:
                X_perm[:, i] = X[perm, i]
            pred_p = model.predict(X_perm)
            rmse_p = float(np.sqrt(np.mean((y - pred_p) ** 2)))
            increases.append(rmse_p - base_rmse)
        out[cname] = {
            "sensors": [c for c in cols if c in name_to_idx],
            "rmse_increase_mean": float(np.mean(increases)),
            "rmse_increase_std": float(np.std(increases, ddof=1)),
        }
    return dict(sorted(out.items(), key=lambda kv: kv[1]["rmse_increase_mean"], reverse=True))


def run_rq3_sensor_reduction(df: pd.DataFrame, best_reg_params: dict) -> dict:
    """Collinearity clustering, single/grouped permutation importance, and subset evaluation."""
    tr_held, te_held, _ = slice_split(df, PRIMARY_HELDOUT_SPLIT)
    tr_tune, va_tune, _ = slice_split(df, PRIMARY_TUNE_SPLIT)

    # 1. Collinearity matrix and hierarchical clustering strictly on Train+Val
    pearson_corr = tr_held[WITH_PV_SENSORS].corr(method="pearson")
    spearman_corr = tr_held[WITH_PV_SENSORS].corr(method="spearman")
    dist_mat = np.clip(1.0 - np.abs(spearman_corr.to_numpy()), 0.0, 1.0)
    np.fill_diagonal(dist_mat, 0.0)
    dist_mat = 0.5 * (dist_mat + dist_mat.T)
    Z = linkage(squareform(dist_mat), method="average")
    cluster_ids = fcluster(Z, t=0.35, criterion="distance")  # |rho| >= 0.65 cluster threshold

    clusters_map: dict[str, list[str]] = {}
    for col, cid in zip(WITH_PV_SENSORS, cluster_ids):
        clusters_map.setdefault(f"cluster_{int(cid)}", []).append(col)

    # 2. Single-feature & grouped permutation importance on Validation (Days 14-16) and Held-out Test (Days 17-21)
    perm_results: dict = {}
    for eval_label, sp_tr, sp_ev in [
        ("validation", tr_tune, va_tune),
        ("heldout_test", tr_held, te_held),
    ]:
        perm_results[eval_label] = {}
        for regime, cols in [("with_pv", WITH_PV_SENSORS), ("no_pv", NO_PV_SENSORS)]:
            perm_results[eval_label][regime] = {}
            for m_name in ["xgb", "rf"]:
                model = build_regressor(m_name, best_reg_params[regime][m_name])
                model.fit(sp_tr[cols].to_numpy(), sp_tr["PPVT"].to_numpy())
                pi = permutation_importance(
                    model,
                    sp_ev[cols].to_numpy(),
                    sp_ev["PPVT"].to_numpy(),
                    scoring="neg_root_mean_squared_error",
                    n_repeats=10,
                    random_state=RANDOM_STATE,
                    n_jobs=1,
                )
                single = {
                    col: {
                        "rmse_increase_mean": float(pi.importances_mean[i]),
                        "rmse_increase_std": float(pi.importances_std[i]),
                    }
                    for i, col in enumerate(cols)
                }
                single_sorted = dict(sorted(single.items(), key=lambda kv: kv[1]["rmse_increase_mean"], reverse=True))
                grouped = grouped_permutation_importance(
                    model,
                    sp_ev[cols].to_numpy(),
                    sp_ev["PPVT"].to_numpy(),
                    cols,
                    clusters_map,
                    n_repeats=10,
                    seed=RANDOM_STATE,
                )
                perm_results[eval_label][regime][m_name] = {
                    "single": single_sorted,
                    "grouped": grouped,
                }

    # 3. Subset evaluation across held-out test and 5 rolling splits using XGBoost (best 9-sensor model family)
    subset_results: dict = {}
    full9_heldout_rmse = None
    full9_rolling_rmses: list[float] = []

    # Pre-cache rolling splits
    rolling_data = [slice_split(df, sp) for sp in ROLLING_SPLITS]

    for sub_name, sub_cols in CANDIDATE_SUBSETS.items():
        base_regime = "with_pv" if "PPV" in sub_cols else "no_pv"
        cfg = dict(best_reg_params[base_regime]["xgb"])
        if len(sub_cols) <= 3:
            cfg["colsample_bytree"] = 1.0

        # Held-out test
        m_held = build_regressor("xgb", cfg)
        m_held.fit(tr_held[sub_cols].to_numpy(), tr_held["PPVT"].to_numpy())
        pred_held = m_held.predict(te_held[sub_cols].to_numpy())
        mh = compute_reg_metrics(te_held["PPVT"].to_numpy(), pred_held, te_held["PPV"].to_numpy())

        # Rolling splits
        rmses, maes, r2s = [], [], []
        for tr_s, te_s, _ in rolling_data:
            m_s = build_regressor("xgb", cfg)
            m_s.fit(tr_s[sub_cols].to_numpy(), tr_s["PPVT"].to_numpy())
            pred_s = m_s.predict(te_s[sub_cols].to_numpy())
            ms = compute_reg_metrics(te_s["PPVT"].to_numpy(), pred_s, te_s["PPV"].to_numpy())
            rmses.append(ms["rmse"])
            maes.append(ms["mae"])
            r2s.append(ms["r2"])

        if sub_name == "full_9":
            full9_heldout_rmse = mh["rmse"]
            full9_rolling_rmses = rmses

        subset_results[sub_name] = {
            "sensors": sub_cols,
            "n_sensors": len(sub_cols),
            "includes_ppv": ("PPV" in sub_cols),
            "heldout_test": mh,
            "rolling_rmse": summarize_rolling(rmses),
            "rolling_mae": summarize_rolling(maes),
            "rolling_r2": summarize_rolling(r2s),
        }

    # Compute compliance relative to full_9
    assert full9_heldout_rmse is not None
    for sub_name, entry in subset_results.items():
        h_rmse = entry["heldout_test"]["rmse"]
        h_rel = ((h_rmse - full9_heldout_rmse) / full9_heldout_rmse) * 100.0
        per_split_rel = [
            ((r_sub - r_full) / r_full) * 100.0
            for r_sub, r_full in zip(entry["rolling_rmse"]["per_split"], full9_rolling_rmses)
        ]
        n_within_10 = int(sum(1 for x in per_split_rel if x <= 10.0))
        entry["vs_full9"] = {
            "heldout_rel_diff_pct": float(h_rel),
            "heldout_within_10pct": bool(h_rel <= 10.0),
            "rolling_rel_diff_pct": summarize_rolling(per_split_rel),
            "rolling_max_rel_diff_pct": float(max(per_split_rel)),
            "rolling_splits_within_10pct": n_within_10,
            "within_10pct_all_5_splits": bool(max(per_split_rel) <= 10.0),
            "within_10pct_all_splits_and_heldout": bool(max(per_split_rel) <= 10.0 and h_rel <= 10.0),
        }

    # High collinearity pairs
    high_corr_pairs = []
    for i, c1 in enumerate(WITH_PV_SENSORS):
        for c2 in WITH_PV_SENSORS[i + 1 :]:
            rp = float(pearson_corr.loc[c1, c2])
            rs = float(spearman_corr.loc[c1, c2])
            if max(abs(rp), abs(rs)) >= 0.60:
                high_corr_pairs.append({
                    "sensor_a": c1,
                    "sensor_b": c2,
                    "pearson_r": rp,
                    "spearman_rho": rs,
                })

    return {
        "collinearity": {
            "pearson_matrix": pearson_corr.round(4).to_dict(),
            "spearman_matrix": spearman_corr.round(4).to_dict(),
            "clusters_spearman_abs_ge_065": clusters_map,
            "high_correlation_pairs": sorted(high_corr_pairs, key=lambda x: abs(x["spearman_rho"]), reverse=True),
        },
        "permutation_importance": perm_results,
        "subsets": subset_results,
    }


def compute_regime_summary(df: pd.DataFrame) -> dict:
    """Characterize operating conditions where PPVT > PPV using Mann-Whitney U and Spearman rho."""
    pos = df[df["y_cls"] == 1]
    neg = df[df["y_cls"] == 0]
    diff_power = df["PPVT"] - df["PPV"]

    features = [
        "G", "Tamb", "Ti", "To", "Tboiler", "Tres", "mdot", "Vwind",
        "dT_col", "T_fluid_mean", "dT_fluid_amb", "q_thermal", "PPV", "PPVT",
    ]
    feature_stats: dict = {}
    n1, n0 = len(pos), len(neg)
    for col in features:
        x1 = pos[col].to_numpy()
        x0 = neg[col].to_numpy()
        u_stat, p_val = stats.mannwhitneyu(x1, x0, alternative="two-sided")
        rank_biserial = float((2.0 * u_stat) / (n1 * n0) - 1.0)
        rho, rho_p = stats.spearmanr(df[col].to_numpy(), diff_power.to_numpy())
        r_val, r_p = stats.pearsonr(df[col].to_numpy(), diff_power.to_numpy())
        feature_stats[col] = {
            "pos_mean": float(np.mean(x1)),
            "pos_median": float(np.median(x1)),
            "pos_iqr": [float(np.percentile(x1, 25)), float(np.percentile(x1, 75))],
            "neg_mean": float(np.mean(x0)),
            "neg_median": float(np.median(x0)),
            "neg_iqr": [float(np.percentile(x0, 25)), float(np.percentile(x0, 75))],
            "mannwhitney_u": float(u_stat),
            "mannwhitney_p": float(p_val),
            "rank_biserial_r": rank_biserial,
            "spearman_rho_with_diff": float(rho),
            "spearman_p": float(rho_p),
            "pearson_r_with_diff": float(r_val),
            "pearson_p": float(r_p),
        }

    # Stratified crossover rates
    g_bins = pd.cut(df["G"], bins=[20, 200, 500, 800, 1500])
    by_g = [
        {
            "bin": str(b),
            "n": int(len(g)),
            "ppvt_gt_ppv_rate": float(g["y_cls"].mean()),
            "mean_diff_W": float((g["PPVT"] - g["PPV"]).mean()),
        }
        for b, g in df.groupby(g_bins, observed=False)
    ]

    mdot_bins = pd.cut(df["mdot"], bins=[-0.001, 0.0001, 0.02, 0.1], labels=["zero_flow", "low_flow", "active_flow"])
    by_mdot = [
        {
            "bin": str(b),
            "n": int(len(g)),
            "ppvt_gt_ppv_rate": float(g["y_cls"].mean()),
            "mean_diff_W": float((g["PPVT"] - g["PPV"]).mean()),
        }
        for b, g in df.groupby(mdot_bins, observed=False)
    ]

    dt_bins = pd.cut(df["dT_col"], bins=[-10, 0, 5, 15, 100])
    by_dt = [
        {
            "bin": str(b),
            "n": int(len(g)),
            "ppvt_gt_ppv_rate": float(g["y_cls"].mean()),
            "mean_diff_W": float((g["PPVT"] - g["PPV"]).mean()),
        }
        for b, g in df.groupby(dt_bins, observed=False)
    ]

    return {
        "n_total": int(len(df)),
        "n_pos": int(n1),
        "n_neg": int(n0),
        "pos_rate": float(df["y_cls"].mean()),
        "feature_comparisons": feature_stats,
        "stratified_rates": {
            "by_irradiance_G": by_g,
            "by_flow_mdot": by_mdot,
            "by_collector_dT": by_dt,
        },
    }


def tune_classifiers(df: pd.DataFrame) -> tuple[dict, dict]:
    """Tune LogisticRegression, RandomForestClassifier, XGBClassifier on PRIMARY_TUNE_SPLIT."""
    tr, va, _ = slice_split(df, PRIMARY_TUNE_SPLIT)
    y_tr = tr["y_cls"].to_numpy()
    y_va = va["y_cls"].to_numpy()
    spw = float((y_tr == 0).sum() / max(1, (y_tr == 1).sum()))

    best_params: dict[str, dict] = {}
    val_metrics: dict[str, dict] = {}
    for regime, cols in [("no_pv", NO_PV_SENSORS), ("with_pv", WITH_PV_SENSORS)]:
        best_params[regime] = {}
        val_metrics[regime] = {}
        X_tr = tr[cols].to_numpy()
        X_va = va[cols].to_numpy()
        for m_name, grid in CLS_PARAM_GRID.items():
            best_auc = -1.0
            best_cfg = None
            best_m = None
            for cfg in grid:
                clf = build_classifier(m_name, cfg, scale_pos_weight=spw)
                clf.fit(X_tr, y_tr)
                prob = clf.predict_proba(X_va)[:, 1]
                pred = clf.predict(X_va)
                m = compute_cls_metrics(y_va, pred, prob)
                if m["roc_auc"] > best_auc:
                    best_auc = m["roc_auc"]
                    best_cfg = cfg
                    best_m = m
            best_params[regime][m_name] = best_cfg
            val_metrics[regime][m_name] = best_m
    return best_params, val_metrics


def run_rq4_and_diagnostics(
    df: pd.DataFrame,
    best_reg_params: dict,
    rq1_out: dict,
) -> tuple[dict, dict]:
    """Run regime characterization, classification evaluation, SHAP, PDP/ICE, and residual diagnostics."""
    tr_held, te_held, _ = slice_split(df, PRIMARY_HELDOUT_SPLIT)
    best_cls_params, val_cls_metrics = tune_classifiers(df)

    # Regime summary stats on full clean daytime and heldout test
    regime_stats_all = compute_regime_summary(df)
    regime_stats_test = compute_regime_summary(te_held)

    # Held-out classification + bootstrap CIs
    y_tr = tr_held["y_cls"].to_numpy()
    y_te = te_held["y_cls"].to_numpy()
    spw_held = float((y_tr == 0).sum() / max(1, (y_tr == 1).sum()))

    cls_heldout: dict = {}
    cls_boot_cis: dict = {}
    fitted_cls: dict = {}
    for regime, cols in [("no_pv", NO_PV_SENSORS), ("with_pv", WITH_PV_SENSORS)]:
        cls_heldout[regime] = {}
        cls_boot_cis[regime] = {}
        X_tr = tr_held[cols].to_numpy()
        X_te = te_held[cols].to_numpy()
        for m_name in ["logreg", "rf", "xgb"]:
            clf = build_classifier(m_name, best_cls_params[regime][m_name], scale_pos_weight=spw_held)
            clf.fit(X_tr, y_tr)
            prob = clf.predict_proba(X_te)[:, 1]
            pred = clf.predict(X_te)
            cls_heldout[regime][m_name] = compute_cls_metrics(y_te, pred, prob)
            fitted_cls[f"{regime}__{m_name}"] = clf
            cls_boot_cis[regime][m_name] = paired_block_bootstrap(
                te_held["date_str"],
                lambda idx, p=pred, pr=prob: compute_cls_metrics(y_te[idx], p[idx], pr[idx]),
                block_len=60,
                n_boot=1000,
                seed=RANDOM_STATE,
            )

    # Rolling classification evaluation
    cls_rolling_raw: dict = {}
    for sp in ROLLING_SPLITS:
        tr_s, te_s, _ = slice_split(df, sp)
        ys_tr = tr_s["y_cls"].to_numpy()
        ys_te = te_s["y_cls"].to_numpy()
        spw_s = float((ys_tr == 0).sum() / max(1, (ys_tr == 1).sum()))
        for regime, cols in [("no_pv", NO_PV_SENSORS), ("with_pv", WITH_PV_SENSORS)]:
            cls_rolling_raw.setdefault(regime, {})
            for m_name in ["logreg", "rf", "xgb"]:
                cls_rolling_raw[regime].setdefault(
                    m_name,
                    {k: [] for k in ["balanced_accuracy", "roc_auc", "precision", "recall", "f1", "macro_f1"]},
                )
                clf = build_classifier(m_name, best_cls_params[regime][m_name], scale_pos_weight=spw_s)
                clf.fit(tr_s[cols].to_numpy(), ys_tr)
                prob_s = clf.predict_proba(te_s[cols].to_numpy())[:, 1]
                pred_s = clf.predict(te_s[cols].to_numpy())
                ms = compute_cls_metrics(ys_te, pred_s, prob_s)
                for k in cls_rolling_raw[regime][m_name]:
                    cls_rolling_raw[regime][m_name][k].append(ms[k])

    cls_rolling = {
        regime: {
            m_name: {k: summarize_rolling(vals) for k, vals in metrics_d.items()}
            for m_name, metrics_d in m_dict.items()
        }
        for regime, m_dict in cls_rolling_raw.items()
    }

    regime_classification = {
        "best_hyperparams": best_cls_params,
        "validation_metrics": val_cls_metrics,
        "heldout_test": cls_heldout,
        "heldout_bootstrap_cis": cls_boot_cis,
        "rolling_splits": cls_rolling,
        "regime_summary_clean_daytime": regime_stats_all,
        "regime_summary_heldout_test": regime_stats_test,
    }

    # --- Diagnostics: Tree SHAP, PDP/ICE, Residual Checks ---
    # 1. Tree SHAP on held-out test for XGB regression & XGB classification (no_pv and with_pv)
    shap_summary: dict = {}
    shap_targets = [
        ("reg_no_pv_xgb", rq1_out["fitted_heldout_models"]["no_pv__xgb"], NO_PV_SENSORS),
        ("reg_with_pv_xgb", rq1_out["fitted_heldout_models"]["with_pv__xgb"], WITH_PV_SENSORS),
        ("cls_no_pv_xgb", fitted_cls["no_pv__xgb"], NO_PV_SENSORS),
        ("cls_with_pv_xgb", fitted_cls["with_pv__xgb"], WITH_PV_SENSORS),
    ]
    for label, model, cols in shap_targets:
        X_te_df = te_held[cols]
        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(X_te_df)
        if isinstance(sv, list):
            sv = sv[1]
        sv_arr = np.asarray(sv, dtype=float)
        if sv_arr.ndim == 3:
            sv_arr = sv_arr[:, :, 1]
        feat_summary = {}
        for i, c in enumerate(cols):
            x_col = X_te_df[c].to_numpy()
            s_col = sv_arr[:, i]
            rho, _ = stats.spearmanr(x_col, s_col)
            feat_summary[c] = {
                "mean_abs_shap": float(np.mean(np.abs(s_col))),
                "mean_shap": float(np.mean(s_col)),
                "std_shap": float(np.std(s_col)),
                "spearman_feature_vs_shap": float(rho) if not np.isnan(rho) else 0.0,
            }
        shap_summary[label] = dict(
            sorted(feat_summary.items(), key=lambda kv: kv[1]["mean_abs_shap"], reverse=True)
        )

    # 2. Partial Dependence & ICE on evenly spaced subsample of held-out test (every 3rd row ~ 1123 rows)
    X_pdp_nopv = te_held[NO_PV_SENSORS].iloc[::3].to_numpy()
    X_pdp_withpv = te_held[WITH_PV_SENSORS].iloc[::3].to_numpy()
    pdp_summary: dict = {}
    for label, model, cols, X_sub in [
        ("reg_no_pv_xgb", rq1_out["fitted_heldout_models"]["no_pv__xgb"], NO_PV_SENSORS, X_pdp_nopv),
        ("reg_with_pv_xgb", rq1_out["fitted_heldout_models"]["with_pv__xgb"], WITH_PV_SENSORS, X_pdp_withpv),
    ]:
        pdp_summary[label] = {}
        for i, col in enumerate(cols):
            pd_res = partial_dependence(
                model,
                X_sub,
                features=[i],
                grid_resolution=20,
                kind="both",
            )
            grid_vals = np.asarray(pd_res["grid_values"][0], dtype=float)
            avg_curve = np.asarray(pd_res["average"][0], dtype=float)
            ice_curves = np.asarray(pd_res["individual"][0], dtype=float)  # shape (n_samples, n_grid)
            ice_std_mean = float(np.mean(np.std(ice_curves, axis=0)))
            ice_centered = ice_curves - ice_curves[:, [0]]
            ice_centered_std_mean = float(np.mean(np.std(ice_centered, axis=0)))
            pdp_summary[label][col] = {
                "grid": [float(v) for v in grid_vals],
                "pdp_mean": [float(v) for v in avg_curve],
                "ice_p10": [float(v) for v in np.percentile(ice_curves, 10, axis=0)],
                "ice_p90": [float(v) for v in np.percentile(ice_curves, 90, axis=0)],
                "pdp_range": float(np.max(avg_curve) - np.min(avg_curve)),
                "pdp_delta_end_minus_start": float(avg_curve[-1] - avg_curve[0]),
                "ice_centered_std_mean": ice_centered_std_mean,
                "ice_raw_std_mean": ice_std_mean,
            }

    # 3. Residual Diagnostics on held-out test
    y_test_reg = te_held["PPVT"].to_numpy()
    diag_cols = WITH_PV_SENSORS + ["dT_col", "dT_fluid_amb", "hour_float", "pv_pair_imbalance"]
    residual_diag: dict = {}
    resid_targets = [
        ("persistence", rq1_out["heldout_preds"]["persistence"]),
        (f"no_pv__{rq1_out['best_models']['no_pv']}", rq1_out["heldout_preds"][f"no_pv__{rq1_out['best_models']['no_pv']}"]),
        (f"with_pv__{rq1_out['best_models']['with_pv']}", rq1_out["heldout_preds"][f"with_pv__{rq1_out['best_models']['with_pv']}"]),
        (f"with_pv_eng__{rq1_out['best_models']['with_pv_eng']}", rq1_out["heldout_preds"][f"with_pv_eng__{rq1_out['best_models']['with_pv_eng']}"]),
    ]
    for label, pred in resid_targets:
        res = y_test_reg - pred
        res_series = pd.Series(res)
        corrs = {}
        for c in diag_cols:
            arr_c = te_held[c].to_numpy()
            pr, pp = stats.pearsonr(res, arr_c)
            sr, sp_p = stats.spearmanr(res, arr_c)
            corrs[c] = {
                "pearson_r": float(pr),
                "pearson_p": float(pp),
                "spearman_rho": float(sr),
                "spearman_p": float(sp_p),
            }
        residual_diag[label] = {
            "bias_mean_W": float(np.mean(res)),
            "std_W": float(np.std(res, ddof=1)),
            "median_W": float(np.median(res)),
            "iqr_W": [float(np.percentile(res, 25)), float(np.percentile(res, 75))],
            "skewness": float(stats.skew(res)),
            "excess_kurtosis": float(stats.kurtosis(res)),
            "acf_lag1": float(res_series.autocorr(1)),
            "acf_lag5": float(res_series.autocorr(5)),
            "acf_lag10": float(res_series.autocorr(10)),
            "acf_lag30": float(res_series.autocorr(30)),
            "acf_lag60": float(res_series.autocorr(60)),
            "feature_correlations": corrs,
        }

    diagnostics = {
        "shap_summary": shap_summary,
        "pdp_ice": pdp_summary,
        "residual_diagnostics": residual_diag,
    }
    return regime_classification, diagnostics
