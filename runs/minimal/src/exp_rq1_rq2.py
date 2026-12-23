"""Stage 2 experiments for RQ1 (Power Prediction & CIs) and RQ2 (Data Efficiency)."""

from __future__ import annotations

import itertools
import numpy as np
import pandas as pd

from common import (
    NO_PV_ENG_FEATURES,
    NO_PV_SENSORS,
    PRIMARY_HELDOUT_SPLIT,
    PRIMARY_TUNE_SPLIT,
    RANDOM_STATE,
    ROLLING_SPLITS,
    WITH_PV_ENG_FEATURES,
    WITH_PV_SENSORS,
    build_regressor,
    compute_reg_metrics,
    paired_block_bootstrap,
    slice_split,
    summarize_rolling,
)


REGIMES = {
    "no_pv": NO_PV_SENSORS,
    "no_pv_eng": NO_PV_ENG_FEATURES,
    "with_pv": WITH_PV_SENSORS,
    "with_pv_eng": WITH_PV_ENG_FEATURES,
}

REG_PARAM_GRID = {
    "ridge": [{"alpha": a} for a in [0.1, 1.0, 10.0, 100.0, 1000.0]],
    "rf": [
        {"n_estimators": 200, "max_depth": d, "min_samples_leaf": l}
        for d, l in itertools.product([8, 14, None], [2, 5, 15])
    ],
    "xgb": [
        {
            "n_estimators": n,
            "max_depth": d,
            "learning_rate": lr,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_lambda": rl,
        }
        for n, d, lr, rl in itertools.product([200, 400], [3, 5, 7], [0.03, 0.08], [1.0, 5.0])
    ],
}


def tune_regressors(df: pd.DataFrame) -> tuple[dict, dict, dict]:
    """Tune Ridge, RF, XGB on PRIMARY_TUNE_SPLIT (Train Days 1-13 -> Val Days 14-16)."""
    tr, va, tune_meta = slice_split(df, PRIMARY_TUNE_SPLIT)
    y_tr = tr["PPVT"].to_numpy()
    y_va = va["PPVT"].to_numpy()
    base_va = va["PPV"].to_numpy()

    best_params: dict[str, dict] = {}
    val_results: dict[str, dict] = {}
    for regime_name, cols in REGIMES.items():
        best_params[regime_name] = {}
        val_results[regime_name] = {}
        X_tr = tr[cols].to_numpy()
        X_va = va[cols].to_numpy()
        for m_name, grid in REG_PARAM_GRID.items():
            best_rmse = float("inf")
            best_cfg = None
            best_metrics = None
            for cfg in grid:
                model = build_regressor(m_name, cfg)
                model.fit(X_tr, y_tr)
                pred = model.predict(X_va)
                m = compute_reg_metrics(y_va, pred, base_va)
                if m["rmse"] < best_rmse:
                    best_rmse = m["rmse"]
                    best_cfg = cfg
                    best_metrics = m
            best_params[regime_name][m_name] = best_cfg
            val_results[regime_name][m_name] = best_metrics

    val_baseline = compute_reg_metrics(y_va, base_va, base_va)
    return best_params, {"split_meta": tune_meta, "baseline": val_baseline, "models": val_results}, tune_meta


def run_rq1(df: pd.DataFrame, best_params: dict) -> dict:
    """Evaluate persistence baseline and tuned regressors on held-out test and 5 rolling splits."""
    tr_full, te_full, held_meta = slice_split(df, PRIMARY_HELDOUT_SPLIT)
    y_tr = tr_full["PPVT"].to_numpy()
    y_te = te_full["PPVT"].to_numpy()
    base_te = te_full["PPV"].to_numpy()

    heldout_metrics: dict[str, dict] = {}
    heldout_preds: dict[str, np.ndarray] = {"persistence": base_te}

    # Baseline on held-out
    heldout_metrics["persistence"] = compute_reg_metrics(y_te, base_te, base_te)

    fitted_heldout_models: dict[str, object] = {}
    for regime_name, cols in REGIMES.items():
        heldout_metrics[regime_name] = {}
        X_tr = tr_full[cols].to_numpy()
        X_te = te_full[cols].to_numpy()
        for m_name in ["ridge", "rf", "xgb"]:
            model = build_regressor(m_name, best_params[regime_name][m_name])
            model.fit(X_tr, y_tr)
            pred = model.predict(X_te)
            key = f"{regime_name}__{m_name}"
            heldout_preds[key] = pred
            heldout_metrics[regime_name][m_name] = compute_reg_metrics(y_te, pred, base_te)
            fitted_heldout_models[key] = model

    # Paired block bootstrap (B=60, 1000 resamples) on held-out test
    boot_cis: dict[str, dict] = {}
    for key, pred in heldout_preds.items():
        def make_fn(p_arr: np.ndarray):
            def _fn(idx: np.ndarray) -> dict[str, float]:
                return compute_reg_metrics(y_te[idx], p_arr[idx], base_te[idx])
            return _fn
        boot_cis[key] = paired_block_bootstrap(te_full["date_str"], make_fn(pred), block_len=60, n_boot=1000, seed=RANDOM_STATE)

    # Pairwise regime comparisons on held-out test with paired block bootstrap
    best_nopv_name = min(["ridge", "rf", "xgb"], key=lambda m: heldout_metrics["no_pv"][m]["rmse"])
    best_withpv_name = min(["ridge", "rf", "xgb"], key=lambda m: heldout_metrics["with_pv"][m]["rmse"])
    best_nopv_eng_name = min(["ridge", "rf", "xgb"], key=lambda m: heldout_metrics["no_pv_eng"][m]["rmse"])
    best_withpv_eng_name = min(["ridge", "rf", "xgb"], key=lambda m: heldout_metrics["with_pv_eng"][m]["rmse"])

    p_nopv = heldout_preds[f"no_pv__{best_nopv_name}"]
    p_withpv = heldout_preds[f"with_pv__{best_withpv_name}"]
    p_nopv_eng = heldout_preds[f"no_pv_eng__{best_nopv_eng_name}"]
    p_withpv_eng = heldout_preds[f"with_pv_eng__{best_withpv_eng_name}"]

    def pairwise_fn(idx: np.ndarray) -> dict[str, float]:
        r_nopv = float(np.sqrt(np.mean((y_te[idx] - p_nopv[idx]) ** 2)))
        r_withpv = float(np.sqrt(np.mean((y_te[idx] - p_withpv[idx]) ** 2)))
        r_nopv_eng = float(np.sqrt(np.mean((y_te[idx] - p_nopv_eng[idx]) ** 2)))
        r_withpv_eng = float(np.sqrt(np.mean((y_te[idx] - p_withpv_eng[idx]) ** 2)))
        return {
            "with_pv_minus_no_pv_rmse": r_withpv - r_nopv,
            "no_pv_eng_minus_no_pv_rmse": r_nopv_eng - r_nopv,
            "with_pv_eng_minus_with_pv_rmse": r_withpv_eng - r_withpv,
        }

    pairwise_cis = paired_block_bootstrap(te_full["date_str"], pairwise_fn, block_len=60, n_boot=1000, seed=RANDOM_STATE)

    # Sensitivity check for bootstrap block length B=30 and B=120 on top models
    block_sensitivity: dict[str, dict] = {}
    for b_len in [30, 120]:
        block_sensitivity[f"B_{b_len}"] = {}
        for key in [f"no_pv__{best_nopv_name}", f"with_pv__{best_withpv_name}"]:
            p_arr = heldout_preds[key]
            block_sensitivity[f"B_{b_len}"][key] = paired_block_bootstrap(
                te_full["date_str"],
                lambda idx, p=p_arr: compute_reg_metrics(y_te[idx], p[idx], base_te[idx]),
                block_len=b_len,
                n_boot=1000,
                seed=RANDOM_STATE,
            )

    # Rolling chronological splits evaluation
    rolling_raw: dict[str, dict[str, list[float]]] = {}
    rolling_meta: list[dict] = []

    def _init_bucket(name: str) -> None:
        if name not in rolling_raw:
            rolling_raw[name] = {
                "mae": [],
                "rmse": [],
                "r2": [],
                "delta_rmse_vs_baseline": [],
                "rel_rmse_pct_vs_baseline": [],
            }

    for sp in ROLLING_SPLITS:
        tr_s, te_s, meta_s = slice_split(df, sp)
        rolling_meta.append(meta_s)
        ys_tr = tr_s["PPVT"].to_numpy()
        ys_te = te_s["PPVT"].to_numpy()
        bs_te = te_s["PPV"].to_numpy()

        _init_bucket("persistence")
        bm = compute_reg_metrics(ys_te, bs_te, bs_te)
        for k in rolling_raw["persistence"]:
            rolling_raw["persistence"][k].append(bm[k])

        for regime_name, cols in REGIMES.items():
            Xs_tr = tr_s[cols].to_numpy()
            Xs_te = te_s[cols].to_numpy()
            for m_name in ["ridge", "rf", "xgb"]:
                key = f"{regime_name}__{m_name}"
                _init_bucket(key)
                model = build_regressor(m_name, best_params[regime_name][m_name])
                model.fit(Xs_tr, ys_tr)
                pred_s = model.predict(Xs_te)
                ms = compute_reg_metrics(ys_te, pred_s, bs_te)
                for k in rolling_raw[key]:
                    rolling_raw[key][k].append(ms[k])

    rolling_summary = {
        key: {metric: summarize_rolling(vals) for metric, vals in m_dict.items()}
        for key, m_dict in rolling_raw.items()
    }

    return {
        "heldout_meta": held_meta,
        "rolling_meta": rolling_meta,
        "heldout_metrics": heldout_metrics,
        "heldout_preds": heldout_preds,
        "fitted_heldout_models": fitted_heldout_models,
        "bootstrap_cis": boot_cis,
        "pairwise_cis": pairwise_cis,
        "block_sensitivity": block_sensitivity,
        "rolling_summary": rolling_summary,
        "best_models": {
            "no_pv": best_nopv_name,
            "with_pv": best_withpv_name,
            "no_pv_eng": best_nopv_eng_name,
            "with_pv_eng": best_withpv_eng_name,
        },
    }


def run_rq2_data_efficiency(df: pd.DataFrame, best_params: dict) -> dict:
    """Evaluate learning curves across contiguous training fractions (5%, 10%, 20%, 50%, 100%)."""
    fractions = [0.05, 0.10, 0.20, 0.50, 1.00]
    tr_held, te_held, _ = slice_split(df, PRIMARY_HELDOUT_SPLIT)

    results: dict = {
        "fractions": fractions,
        "prefix_rolling": {},
        "prefix_heldout": {},
        "trailing_diagnostic_rolling": {},
    }

    for regime_name in ["no_pv", "with_pv"]:
        cols = REGIMES[regime_name]
        results["prefix_rolling"][regime_name] = {}
        results["prefix_heldout"][regime_name] = {}

        for m_name in ["ridge", "rf", "xgb"]:
            cfg = best_params[regime_name][m_name]
            results["prefix_rolling"][regime_name][m_name] = {}
            results["prefix_heldout"][regime_name][m_name] = {}

            for frac in fractions:
                fkey = f"{int(frac * 100)}pct"
                # Held-out primary split prefix
                n_sub_h = max(30, int(round(frac * len(tr_held))))
                sub_tr_h = tr_held.iloc[:n_sub_h]
                model_h = build_regressor(m_name, cfg)
                model_h.fit(sub_tr_h[cols].to_numpy(), sub_tr_h["PPVT"].to_numpy())
                pred_h = model_h.predict(te_held[cols].to_numpy())
                mh = compute_reg_metrics(te_held["PPVT"].to_numpy(), pred_h, te_held["PPV"].to_numpy())
                mh["train_rows"] = int(n_sub_h)
                mh["train_days"] = int(sub_tr_h["date_str"].nunique())
                results["prefix_heldout"][regime_name][m_name][fkey] = mh

                # Rolling 5 splits prefix
                rmses, maes, r2s, rows_list = [], [], [], []
                for sp in ROLLING_SPLITS:
                    tr_s, te_s, _ = slice_split(df, sp)
                    n_sub = max(30, int(round(frac * len(tr_s))))
                    sub_tr = tr_s.iloc[:n_sub]
                    model = build_regressor(m_name, cfg)
                    model.fit(sub_tr[cols].to_numpy(), sub_tr["PPVT"].to_numpy())
                    pred_s = model.predict(te_s[cols].to_numpy())
                    ms = compute_reg_metrics(te_s["PPVT"].to_numpy(), pred_s, te_s["PPV"].to_numpy())
                    rmses.append(ms["rmse"])
                    maes.append(ms["mae"])
                    r2s.append(ms["r2"])
                    rows_list.append(int(n_sub))
                results["prefix_rolling"][regime_name][m_name][fkey] = {
                    "mean_train_rows": float(np.mean(rows_list)),
                    "rmse": summarize_rolling(rmses),
                    "mae": summarize_rolling(maes),
                    "r2": summarize_rolling(r2s),
                }

        # Trailing contiguous window diagnostic for xgb (most recent k% before test)
        results["trailing_diagnostic_rolling"][regime_name] = {}
        cfg_xgb = best_params[regime_name]["xgb"]
        for frac in fractions:
            fkey = f"{int(frac * 100)}pct"
            rmses, r2s = [], []
            for sp in ROLLING_SPLITS:
                tr_s, te_s, _ = slice_split(df, sp)
                n_sub = max(30, int(round(frac * len(tr_s))))
                sub_tr = tr_s.iloc[-n_sub:]
                model = build_regressor("xgb", cfg_xgb)
                model.fit(sub_tr[cols].to_numpy(), sub_tr["PPVT"].to_numpy())
                pred_s = model.predict(te_s[cols].to_numpy())
                ms = compute_reg_metrics(te_s["PPVT"].to_numpy(), pred_s, te_s["PPV"].to_numpy())
                rmses.append(ms["rmse"])
                r2s.append(ms["r2"])
            results["trailing_diagnostic_rolling"][regime_name][fkey] = {
                "rmse": summarize_rolling(rmses),
                "r2": summarize_rolling(r2s),
            }

    return results
