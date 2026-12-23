"""Stage 2 master runner assembling runs/minimal/metrics.json deterministically."""

from __future__ import annotations

import json
import time
from pathlib import Path
import sys

# Ensure runs/minimal/src is on sys.path regardless of cwd
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from common import load_clean_data
from exp_rq1_rq2 import run_rq1, run_rq2_data_efficiency, tune_regressors
from exp_rq3_rq4 import run_rq3_sensor_reduction, run_rq4_and_diagnostics


OUT_PATH = Path("runs/minimal/metrics.json")


def main() -> None:
    t0 = time.perf_counter()
    df_clean, dataset_summary = load_clean_data()
    print(
        f"Loaded clean daytime data: {dataset_summary['clean_daytime_rows']} rows "
        f"(raw={dataset_summary['raw_rows']}, faults_removed={dataset_summary['fault_rows_removed']})"
    )

    best_reg_params, val_tuning_summary, tune_meta = tune_regressors(df_clean)
    print(f"Tuning done ({time.perf_counter() - t0:.1f}s)")

    rq1_out = run_rq1(df_clean, best_reg_params)
    print(f"RQ1 (heldout + bootstrap + 5 rolling splits) done ({time.perf_counter() - t0:.1f}s)")

    rq2_out = run_rq2_data_efficiency(df_clean, best_reg_params)
    print(f"RQ2 (data efficiency curves) done ({time.perf_counter() - t0:.1f}s)")

    rq3_out = run_rq3_sensor_reduction(df_clean, best_reg_params)
    print(f"RQ3 (collinearity, permutation importance, sensor subsets) done ({time.perf_counter() - t0:.1f}s)")

    regime_cls, diagnostics = run_rq4_and_diagnostics(df_clean, best_reg_params, rq1_out)
    print(f"RQ4 (classification, SHAP, PDP/ICE, residuals) done ({time.perf_counter() - t0:.1f}s)")

    metrics_payload = {
        "condition": "minimal",
        "random_state": 42,
        "dataset_summary": dataset_summary,
        "splits": {
            "primary_tune": tune_meta,
            "primary_heldout": rq1_out["heldout_meta"],
            "rolling_splits": rq1_out["rolling_meta"],
        },
        "models": {
            "best_hyperparams": best_reg_params,
            "best_model_per_regime_heldout": rq1_out["best_models"],
            "validation_tuning": val_tuning_summary,
            "heldout_test": rq1_out["heldout_metrics"],
            "rolling_splits": rq1_out["rolling_summary"],
        },
        "confidence_intervals": {
            "method": "paired_same_day_moving_block_bootstrap",
            "block_length": 60,
            "n_bootstrap": 1000,
            "random_state": 42,
            "heldout_test": rq1_out["bootstrap_cis"],
            "pairwise_comparisons": rq1_out["pairwise_cis"],
            "block_length_sensitivity": rq1_out["block_sensitivity"],
        },
        "data_efficiency": rq2_out,
        "sensor_reduction": rq3_out,
        "regime_classification": regime_cls,
        "diagnostics": diagnostics,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    print(f"\nSaved metrics to {OUT_PATH} in {time.perf_counter() - t0:.1f}s")
    print("\n--- RQ1 Held-Out Test Summary ---")
    base_h = rq1_out["heldout_metrics"]["persistence"]
    print(f"  persistence: RMSE={base_h['rmse']:.3f}, MAE={base_h['mae']:.3f}, R2={base_h['r2']:.4f}")
    for regime in ["no_pv", "no_pv_eng", "with_pv", "with_pv_eng"]:
        for m_name in ["ridge", "rf", "xgb"]:
            m = rq1_out["heldout_metrics"][regime][m_name]
            ci = rq1_out["bootstrap_cis"][f"{regime}__{m_name}"]["rmse"]
            print(
                f"  {regime:11s} | {m_name:5s}: RMSE={m['rmse']:.3f} [{ci['ci95_low']:.3f}, {ci['ci95_high']:.3f}], "
                f"MAE={m['mae']:.3f}, R2={m['r2']:.4f}, dRMSE={m['delta_rmse_vs_baseline']:+.3f} ({m['rel_rmse_pct_vs_baseline']:+.2f}%)"
            )

    print("\n--- RQ1 Rolling 5-Split Mean +/- 95% CI ---")
    for key in [
        "persistence",
        "no_pv__ridge", "no_pv__rf", "no_pv__xgb",
        "no_pv_eng__xgb",
        "with_pv__ridge", "with_pv__rf", "with_pv__xgb",
        "with_pv_eng__xgb",
    ]:
        r = rq1_out["rolling_summary"][key]["rmse"]
        r2 = rq1_out["rolling_summary"][key]["r2"]
        print(
            f"  {key:18s}: RMSE={r['mean']:.3f} +/- {r['ci95_halfwidth']:.3f} "
            f"[{r['ci95_low']:.3f}, {r['ci95_high']:.3f}], R2={r2['mean']:.4f}"
        )

    print("\n--- RQ3 Subsets Within +10% Across All 5 Splits & Heldout ---")
    for sub_name, sub_d in rq3_out["subsets"].items():
        vs = sub_d["vs_full9"]
        print(
            f"  {sub_name:22s} ({sub_d['n_sensors']}): held={sub_d['heldout_test']['rmse']:.3f} ({vs['heldout_rel_diff_pct']:+.2f}%), "
            f"roll_mean={sub_d['rolling_rmse']['mean']:.3f} ({vs['rolling_rel_diff_pct']['mean']:+.2f}%, max={vs['rolling_max_rel_diff_pct']:+.2f}%), "
            f"splits<=10%={vs['rolling_splits_within_10pct']}/5"
        )

    print("\n--- RQ4 Classification Summary (Held-Out & Rolling Mean) ---")
    for regime in ["no_pv", "with_pv"]:
        for m_name in ["logreg", "rf", "xgb"]:
            h = regime_cls["heldout_test"][regime][m_name]
            rm = regime_cls["rolling_splits"][regime][m_name]
            print(
                f"  {regime:7s} | {m_name:6s}: heldout AUC={h['roc_auc']:.4f}, BAcc={h['balanced_accuracy']:.4f}, "
                f"F1={h['f1']:.4f}, macroF1={h['macro_f1']:.4f} | "
                f"roll AUC={rm['roc_auc']['mean']:.4f}+/-{rm['roc_auc']['ci95_halfwidth']:.4f}"
            )


if __name__ == "__main__":
    main()
