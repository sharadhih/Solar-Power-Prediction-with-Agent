"""Stage 2 (Part 1): Hyperparameter tuning on canonical Val and RQ1 evaluation."""
from __future__ import annotations

import json
import numpy as np
from common import (
    ALL_FEATURES,
    CACHE_DIR,
    CANONICAL_SPLITS,
    ENV_FEATURES,
    build_classifier,
    build_regressor,
    classification_metrics,
    get_canonical_splits,
    get_rolling_splits,
    load_clean_data,
    multi_split_summary,
    paired_block_bootstrap,
    regression_metrics,
)


def tune_regressors(splits: dict) -> dict:
    """Tune Ridge, RF, XGB on canonical Train -> Val for both env_only and with_ppv."""
    tr, va = splits["train"], splits["val"]
    y_tr, y_va = tr["PPVT"].to_numpy(), va["PPVT"].to_numpy()

    grids = {
        "ridge": [{"alpha": a} for a in [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]],
        "rf": [
            {"n_estimators": 200, "max_depth": d, "min_samples_leaf": l}
            for d in [8, 12, 16, None]
            for l in [1, 3, 5]
        ],
        "xgb": [
            {
                "n_estimators": n_est,
                "max_depth": md,
                "learning_rate": lr,
                "subsample": 0.8,
                "colsample_bytree": cs,
                "reg_lambda": rl,
            }
            for n_est in [200, 400]
            for md in [3, 5, 7]
            for lr in [0.03, 0.05, 0.1]
            for cs in [0.8, 1.0]
            for rl in [1.0, 5.0]
        ],
    }

    best = {}
    for regime_name, feats in [("env_only", ENV_FEATURES), ("with_ppv", ALL_FEATURES)]:
        X_tr = tr[feats].to_numpy()
        X_va = va[feats].to_numpy()
        best[regime_name] = {}
        for arch, param_list in grids.items():
            best_rmse = float("inf")
            best_params = None
            best_val_metrics = None
            for params in param_list:
                model = build_regressor(arch, params)
                model.fit(X_tr, y_tr)
                pred = model.predict(X_va)
                m = regression_metrics(y_va, pred)
                if m["rmse"] < best_rmse:
                    best_rmse = m["rmse"]
                    best_params = params
                    best_val_metrics = m
            best[regime_name][arch] = {
                "best_params": best_params,
                "val_metrics": best_val_metrics,
                "n_candidates": len(param_list),
            }
            print(f"Tuned reg {regime_name}/{arch}: val_rmse={best_rmse:.4f}, params={best_params}")
    return best


def tune_classifiers(splits: dict) -> dict:
    """Tune LogReg, RF, XGB classifiers on canonical Train -> Val maximizing balanced_accuracy (tie-break roc_auc)."""
    tr, va = splits["train"], splits["val"]
    y_tr, y_va = tr["regime_gt"].to_numpy(), va["regime_gt"].to_numpy()
    pos = int((y_tr == 1).sum())
    neg = int((y_tr == 0).sum())
    spw = neg / pos

    grids = {
        "logreg": [{"C": c} for c in [0.01, 0.1, 1.0, 10.0, 100.0]],
        "rf": [
            {"n_estimators": 200, "max_depth": d, "min_samples_leaf": l}
            for d in [6, 10, 14, None]
            for l in [1, 5, 10]
        ],
        "xgb": [
            {
                "n_estimators": n_est,
                "max_depth": md,
                "learning_rate": lr,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "reg_lambda": rl,
            }
            for n_est in [200, 400]
            for md in [3, 5]
            for lr in [0.03, 0.05, 0.1]
            for rl in [1.0, 5.0]
        ],
    }

    best = {}
    for regime_name, feats in [("env_only", ENV_FEATURES), ("with_ppv", ALL_FEATURES)]:
        X_tr = tr[feats].to_numpy()
        X_va = va[feats].to_numpy()
        best[regime_name] = {}
        for arch, param_list in grids.items():
            best_score = (-1.0, -1.0)
            best_params = None
            best_val_metrics = None
            for params in param_list:
                model = build_classifier(arch, params, scale_pos_weight=spw)
                model.fit(X_tr, y_tr)
                prob = model.predict_proba(X_va)[:, 1]
                pred = (prob >= 0.5).astype(int)
                m = classification_metrics(y_va, pred, prob)
                score = (m["balanced_accuracy"], m["roc_auc"])
                if score > best_score:
                    best_score = score
                    best_params = params
                    best_val_metrics = m
            best[regime_name][arch] = {
                "best_params": best_params,
                "val_metrics": best_val_metrics,
                "scale_pos_weight_train": float(spw),
                "n_candidates": len(param_list),
            }
            print(
                f"Tuned clf {regime_name}/{arch}: val_bacc={best_val_metrics['balanced_accuracy']:.4f}, "
                f"auc={best_val_metrics['roc_auc']:.4f}, params={best_params}"
            )
    return best


def run_rq1(df, tuning: dict) -> dict:
    can = get_canonical_splits(df)
    roll = get_rolling_splits(df)

    tr, va, te = can["train"], can["val"], can["test"]
    y_tr, y_va, y_te = tr["PPVT"].to_numpy(), va["PPVT"].to_numpy(), te["PPVT"].to_numpy()
    base_tr, base_va, base_te = tr["PPV"].to_numpy(), va["PPV"].to_numpy(), te["PPV"].to_numpy()

    models_out = {}
    ci_out = {}

    # Persistence baseline
    base_train_m = regression_metrics(y_tr, base_tr)
    base_val_m = regression_metrics(y_va, base_va)
    base_test_m = regression_metrics(y_te, base_te)
    base_roll_list = []
    for sp in roll:
        m = regression_metrics(sp["test"]["PPVT"].to_numpy(), sp["test"]["PPV"].to_numpy())
        base_roll_list.append(m)

    models_out["persistence_ppv"] = {
        "feature_set": "persistence",
        "n_features": 1,
        "canonical": {
            "train": base_train_m,
            "val": base_val_m,
            "test": base_test_m,
            "test_delta_vs_baseline": {"rmse_abs": 0.0, "rmse_pct": 0.0, "mae_abs": 0.0, "r2_abs": 0.0},
        },
        "rolling_5splits": {
            "mae": multi_split_summary([m["mae"] for m in base_roll_list]),
            "rmse": multi_split_summary([m["rmse"] for m in base_roll_list]),
            "r2": multi_split_summary([m["r2"] for m in base_roll_list]),
        },
    }
    ci_out["persistence_ppv"] = paired_block_bootstrap(y_te, base_te, base_te, n_boot=1000, block_size=30)

    # Trained models across both regimes
    for regime_name, feats in [("env_only", ENV_FEATURES), ("with_ppv", ALL_FEATURES)]:
        X_tr, X_va, X_te = tr[feats].to_numpy(), va[feats].to_numpy(), te[feats].to_numpy()
        for arch in ["ridge", "rf", "xgb"]:
            key = f"{arch}_{regime_name}"
            params = tuning["regression"][regime_name][arch]["best_params"]
            model = build_regressor(arch, params)
            model.fit(X_tr, y_tr)
            pred_tr = model.predict(X_tr)
            pred_va = model.predict(X_va)
            pred_te = model.predict(X_te)

            m_tr = regression_metrics(y_tr, pred_tr)
            m_va = regression_metrics(y_va, pred_va)
            m_te = regression_metrics(y_te, pred_te)

            ci_out[key] = paired_block_bootstrap(y_te, pred_te, base_te, n_boot=1000, block_size=30)

            # Rolling 5 splits
            r_maes, r_rmses, r_r2s, r_d_abs, r_d_pct = [], [], [], [], []
            for sp, b_m in zip(roll, base_roll_list):
                m_sp = build_regressor(arch, params)
                m_sp.fit(sp["train"][feats].to_numpy(), sp["train"]["PPVT"].to_numpy())
                p_sp = m_sp.predict(sp["test"][feats].to_numpy())
                rm = regression_metrics(sp["test"]["PPVT"].to_numpy(), p_sp)
                r_maes.append(rm["mae"])
                r_rmses.append(rm["rmse"])
                r_r2s.append(rm["r2"])
                r_d_abs.append(rm["rmse"] - b_m["rmse"])
                r_d_pct.append((rm["rmse"] - b_m["rmse"]) / b_m["rmse"] * 100.0)

            models_out[key] = {
                "architecture": arch,
                "feature_set": regime_name,
                "n_features": len(feats),
                "features": feats,
                "params": params,
                "canonical": {
                    "train": m_tr,
                    "val": m_va,
                    "test": m_te,
                    "test_delta_vs_baseline": {
                        "rmse_abs": float(m_te["rmse"] - base_test_m["rmse"]),
                        "rmse_pct": float((m_te["rmse"] - base_test_m["rmse"]) / base_test_m["rmse"] * 100.0),
                        "mae_abs": float(m_te["mae"] - base_test_m["mae"]),
                        "r2_abs": float(m_te["r2"] - base_test_m["r2"]),
                    },
                },
                "rolling_5splits": {
                    "mae": multi_split_summary(r_maes),
                    "rmse": multi_split_summary(r_rmses),
                    "r2": multi_split_summary(r_r2s),
                    "delta_rmse_vs_baseline": multi_split_summary(r_d_abs),
                    "delta_rmse_pct_vs_baseline": multi_split_summary(r_d_pct),
                },
            }
            print(
                f"RQ1 {key:15s}: test RMSE={m_te['rmse']:.3f} (CI [{ci_out[key]['rmse']['ci_low']:.3f}, {ci_out[key]['rmse']['ci_high']:.3f}]), "
                f"R2={m_te['r2']:.4f}, rolling RMSE={models_out[key]['rolling_5splits']['rmse']['mean']:.3f}±{models_out[key]['rolling_5splits']['rmse']['ci_95_halfwidth']:.3f}"
            )

    return {"models": models_out, "confidence_intervals": ci_out}


def main() -> None:
    df = load_clean_data()
    print(f"Loaded clean daytime df: {df.shape}")
    can = get_canonical_splits(df)
    for k, sdf in can.items():
        print(f"  Canonical {k}: {len(sdf)} rows ({sdf['date'].min()}..{sdf['date'].max()})")

    tuning_file = CACHE_DIR / "tuning.json"
    if tuning_file.exists():
        tuning = json.loads(tuning_file.read_text())
        print("Loaded cached tuning.json")
    else:
        tuning = {
            "regression": tune_regressors(can),
            "classification": tune_classifiers(can),
        }
        tuning_file.write_text(json.dumps(tuning, indent=2))
        print("Saved cache/tuning.json")

    rq1_file = CACHE_DIR / "rq1.json"
    rq1 = run_rq1(df, tuning)
    rq1_file.write_text(json.dumps(rq1, indent=2))
    print("Saved cache/rq1.json")


if __name__ == "__main__":
    main()
