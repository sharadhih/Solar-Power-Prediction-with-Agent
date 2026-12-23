"""Stage 2 (Part 2): RQ2 Calibration Data Efficiency across 5 rolling splits."""
from __future__ import annotations

import json
import numpy as np
from common import (
    ALL_FEATURES,
    CACHE_DIR,
    ENV_FEATURES,
    build_regressor,
    get_rolling_splits,
    load_clean_data,
    multi_split_summary,
    regression_metrics,
)

FRACTIONS = [0.05, 0.10, 0.20, 0.50, 1.00]


def main() -> None:
    df = load_clean_data()
    roll = get_rolling_splits(df)
    tuning = json.loads((CACHE_DIR / "tuning.json").read_text())

    # Persistence baseline across the 5 rolling test sets
    base_rmses = [
        regression_metrics(sp["test"]["PPVT"].to_numpy(), sp["test"]["PPV"].to_numpy())["rmse"]
        for sp in roll
    ]
    results = {
        "fractions": FRACTIONS,
        "window_definition": "trailing_contiguous_suffix",
        "persistence_baseline_rolling_rmse": multi_split_summary(base_rmses),
        "curves": {},
    }

    for regime_name, feats in [("env_only", ENV_FEATURES), ("with_ppv", ALL_FEATURES)]:
        for arch in ["ridge", "rf", "xgb"]:
            key = f"{arch}_{regime_name}"
            params = tuning["regression"][regime_name][arch]["best_params"]
            results["curves"][key] = {}

            for frac in FRACTIONS:
                frac_key = f"{int(round(frac * 100))}pct"
                n_train_rows = []
                maes, rmses, r2s, d_pcts = [], [], [], []

                for sp, b_rmse in zip(roll, base_rmses):
                    tr_df = sp["train"]
                    te_df = sp["test"]
                    k = max(1, int(np.ceil(len(tr_df) * frac)))
                    sub_tr = tr_df.iloc[-k:]
                    n_train_rows.append(int(len(sub_tr)))

                    model = build_regressor(arch, params)
                    model.fit(sub_tr[feats].to_numpy(), sub_tr["PPVT"].to_numpy())
                    pred = model.predict(te_df[feats].to_numpy())
                    m = regression_metrics(te_df["PPVT"].to_numpy(), pred)

                    maes.append(m["mae"])
                    rmses.append(m["rmse"])
                    r2s.append(m["r2"])
                    d_pcts.append((m["rmse"] - b_rmse) / b_rmse * 100.0)

                results["curves"][key][frac_key] = {
                    "fraction": frac,
                    "mean_train_rows": float(np.mean(n_train_rows)),
                    "train_rows_per_split": n_train_rows,
                    "mae": multi_split_summary(maes),
                    "rmse": multi_split_summary(rmses),
                    "r2": multi_split_summary(r2s),
                    "delta_rmse_pct_vs_baseline": multi_split_summary(d_pcts),
                }
            c5 = results["curves"][key]["5pct"]["rmse"]
            c100 = results["curves"][key]["100pct"]["rmse"]
            print(
                f"RQ2 {key:15s}: 5% RMSE={c5['mean']:.3f}±{c5['ci_95_halfwidth']:.3f} -> "
                f"100% RMSE={c100['mean']:.3f}±{c100['ci_95_halfwidth']:.3f}"
            )

    (CACHE_DIR / "rq2.json").write_text(json.dumps(results, indent=2))
    print("Saved cache/rq2.json")


if __name__ == "__main__":
    main()
