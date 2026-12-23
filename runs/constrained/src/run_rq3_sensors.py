"""Stage 2 (Part 3): RQ3 Sensor importance (single & grouped) and compact subset evaluation."""
from __future__ import annotations

import json
import numpy as np
from sklearn.inspection import permutation_importance
from sklearn.metrics import root_mean_squared_error
from common import (
    ALL_FEATURES,
    CACHE_DIR,
    CLUSTERS,
    ENV_FEATURES,
    RANDOM_STATE,
    build_regressor,
    get_canonical_splits,
    get_rolling_splits,
    load_clean_data,
    multi_split_summary,
    regression_metrics,
)


def grouped_permutation_importance(
    model, X: np.ndarray, y: np.ndarray, feature_names: list[str], clusters: dict, n_repeats: int = 10
) -> dict[str, dict[str, float]]:
    """Compute RMSE increase when permuting each collinear feature cluster jointly."""
    rng = np.random.default_rng(RANDOM_STATE)
    base_rmse = float(root_mean_squared_error(y, model.predict(X)))
    out = {}
    for cname, cols in clusters.items():
        idxs = [feature_names.index(c) for c in cols if c in feature_names]
        if not idxs:
            continue
        deltas = []
        for _ in range(n_repeats):
            Xp = X.copy()
            perm = rng.permutation(len(X))
            for i in idxs:
                Xp[:, i] = Xp[perm, i]
            perm_rmse = float(root_mean_squared_error(y, model.predict(Xp)))
            deltas.append(perm_rmse - base_rmse)
        out[cname] = {
            "features": [feature_names[i] for i in idxs],
            "mean_rmse_increase": float(np.mean(deltas)),
            "std_rmse_increase": float(np.std(deltas, ddof=1)),
        }
    return dict(sorted(out.items(), key=lambda kv: kv[1]["mean_rmse_increase"], reverse=True))


def main() -> None:
    df = load_clean_data()
    can = get_canonical_splits(df)
    roll = get_rolling_splits(df)
    tuning = json.loads((CACHE_DIR / "tuning.json").read_text())
    rq1 = json.loads((CACHE_DIR / "rq1.json").read_text())

    # Pick best architecture on canonical Val for each regime (and verify on rolling)
    best_arch_with_ppv = min(
        ["ridge", "rf", "xgb"],
        key=lambda a: tuning["regression"]["with_ppv"][a]["val_metrics"]["rmse"],
    )
    best_arch_env = min(
        ["ridge", "rf", "xgb"],
        key=lambda a: tuning["regression"]["env_only"][a]["val_metrics"]["rmse"],
    )
    print(f"Best Val architectures -> with_ppv: {best_arch_with_ppv}, env_only: {best_arch_env}")

    # 1. Single-feature and grouped permutation importance on canonical Test
    perm_results = {}
    for regime_name, feats, arch in [
        ("with_ppv", ALL_FEATURES, best_arch_with_ppv),
        ("env_only", ENV_FEATURES, best_arch_env),
    ]:
        params = tuning["regression"][regime_name][arch]["best_params"]
        model = build_regressor(arch, params)
        model.fit(can["train"][feats].to_numpy(), can["train"]["PPVT"].to_numpy())
        X_te = can["test"][feats].to_numpy()
        y_te = can["test"]["PPVT"].to_numpy()

        pi = permutation_importance(
            model,
            X_te,
            y_te,
            scoring="neg_root_mean_squared_error",
            n_repeats=10,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        single = {
            feats[i]: {
                "mean_rmse_increase": float(pi.importances_mean[i]),
                "std_rmse_increase": float(pi.importances_std[i]),
            }
            for i in np.argsort(-pi.importances_mean)
        }
        grouped = grouped_permutation_importance(model, X_te, y_te, feats, CLUSTERS, n_repeats=10)
        perm_results[regime_name] = {
            "model": f"{arch}_{regime_name}",
            "canonical_test_single": single,
            "canonical_test_grouped": grouped,
        }

    # Also compute rolling 5-split single & grouped permutation importance for best with_ppv model
    roll_single_acc = {f: [] for f in ALL_FEATURES}
    roll_group_acc = {c: [] for c in CLUSTERS}
    params_full = tuning["regression"]["with_ppv"][best_arch_with_ppv]["best_params"]
    for sp in roll:
        m_sp = build_regressor(best_arch_with_ppv, params_full)
        m_sp.fit(sp["train"][ALL_FEATURES].to_numpy(), sp["train"]["PPVT"].to_numpy())
        X_s = sp["test"][ALL_FEATURES].to_numpy()
        y_s = sp["test"]["PPVT"].to_numpy()
        pi_s = permutation_importance(
            m_sp, X_s, y_s, scoring="neg_root_mean_squared_error", n_repeats=10, random_state=RANDOM_STATE, n_jobs=-1
        )
        for i, f in enumerate(ALL_FEATURES):
            roll_single_acc[f].append(float(pi_s.importances_mean[i]))
        gr_s = grouped_permutation_importance(m_sp, X_s, y_s, ALL_FEATURES, CLUSTERS, n_repeats=10)
        for cname, info in gr_s.items():
            roll_group_acc[cname].append(info["mean_rmse_increase"])

    perm_results["with_ppv"]["rolling_5splits_single"] = {
        f: multi_split_summary(roll_single_acc[f])
        for f in sorted(ALL_FEATURES, key=lambda x: np.mean(roll_single_acc[x]), reverse=True)
    }
    perm_results["with_ppv"]["rolling_5splits_grouped"] = {
        c: multi_split_summary(roll_group_acc[c])
        for c in sorted(CLUSTERS, key=lambda x: np.mean(roll_group_acc[x]), reverse=True)
    }

    # 2. Compact sensor subsets evaluated across all 5 rolling splits against full 9-sensor model
    # Check both the best overall 9-sensor model AND each split's full 9-sensor RMSE
    full_roll_rmses = rq1["models"][f"{best_arch_with_ppv}_with_ppv"]["rolling_5splits"]["rmse"]["per_split"]

    candidate_subsets = [
        ("ppv_only_1", ["PPV"]),
        ("g_only_1", ["G"]),
        ("ppv_g_2", ["PPV", "G"]),
        ("ppv_to_2", ["PPV", "To"]),
        ("ppv_ti_2", ["PPV", "Ti"]),
        ("ppv_tamb_2", ["PPV", "Tamb"]),
        ("ppv_mdot_2", ["PPV", "m_dot"]),
        ("ppv_g_to_3", ["PPV", "G", "To"]),
        ("ppv_g_ti_3", ["PPV", "G", "Ti"]),
        ("ppv_g_tamb_3", ["PPV", "G", "Tamb"]),
        ("ppv_g_mdot_3", ["PPV", "G", "m_dot"]),
        ("ppv_to_ti_3", ["PPV", "To", "Ti"]),
        ("ppv_to_mdot_3", ["PPV", "To", "m_dot"]),
        ("ppv_g_to_ti_4", ["PPV", "G", "To", "Ti"]),
        ("ppv_g_to_mdot_4", ["PPV", "G", "To", "m_dot"]),
        ("ppv_g_ti_mdot_4", ["PPV", "G", "Ti", "m_dot"]),
        ("ppv_g_tamb_to_4", ["PPV", "G", "Tamb", "To"]),
        ("ppv_g_to_ti_mdot_5", ["PPV", "G", "To", "Ti", "m_dot"]),
        ("ppv_g_tamb_to_ti_5", ["PPV", "G", "Tamb", "To", "Ti"]),
        ("g_to_2_nopv", ["G", "To"]),
        ("g_tamb_to_3_nopv", ["G", "Tamb", "To"]),
        ("g_to_ti_mdot_4_nopv", ["G", "To", "Ti", "m_dot"]),
        ("g_tamb_to_ti_mdot_5_nopv", ["G", "Tamb", "To", "Ti", "m_dot"]),
    ]

    subset_results = {}
    for sub_name, sub_feats in candidate_subsets:
        # Adjust colsample_bytree if < 1.0 and len(sub_feats) == 1
        sub_params = dict(params_full)
        if len(sub_feats) == 1 and "colsample_bytree" in sub_params:
            sub_params["colsample_bytree"] = 1.0

        rmses, maes, r2s, rel_diffs = [], [], [], []
        for idx_sp, sp in enumerate(roll):
            m_sub = build_regressor(best_arch_with_ppv, sub_params)
            m_sub.fit(sp["train"][sub_feats].to_numpy(), sp["train"]["PPVT"].to_numpy())
            pred_sub = m_sub.predict(sp["test"][sub_feats].to_numpy())
            rm = regression_metrics(sp["test"]["PPVT"].to_numpy(), pred_sub)
            rmses.append(rm["rmse"])
            maes.append(rm["mae"])
            r2s.append(rm["r2"])
            rel_pct = (rm["rmse"] - full_roll_rmses[idx_sp]) / full_roll_rmses[idx_sp] * 100.0
            rel_diffs.append(float(rel_pct))

        within_10 = sum(1 for d in rel_diffs if d <= 10.0)
        subset_results[sub_name] = {
            "features": sub_feats,
            "n_sensors": len(sub_feats),
            "includes_ppv": "PPV" in sub_feats,
            "rmse": multi_split_summary(rmses),
            "mae": multi_split_summary(maes),
            "r2": multi_split_summary(r2s),
            "rel_rmse_pct_vs_full9_per_split": rel_diffs,
            "rel_rmse_pct_vs_full9_mean": float(np.mean(rel_diffs)),
            "rel_rmse_pct_vs_full9_max": float(np.max(rel_diffs)),
            "splits_within_10pct": int(within_10),
            "accepted_5of5": bool(within_10 == 5),
        }
        print(
            f"RQ3 {sub_name:24s} ({len(sub_feats)}): RMSE={np.mean(rmses):.3f}, "
            f"max_rel_diff={np.max(rel_diffs):+.2f}%, pass={within_10}/5"
        )

    out = {
        "reference_full_9_model": f"{best_arch_with_ppv}_with_ppv",
        "reference_full_9_rolling_rmse": rq1["models"][f"{best_arch_with_ppv}_with_ppv"]["rolling_5splits"]["rmse"],
        "acceptance_threshold_pct": 10.0,
        "permutation_importance": perm_results,
        "subsets": subset_results,
    }
    (CACHE_DIR / "rq3.json").write_text(json.dumps(out, indent=2))
    print("Saved cache/rq3.json")


if __name__ == "__main__":
    main()
