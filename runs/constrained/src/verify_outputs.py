"""Stage 3: Automated verification of leakage, split counts, schema, and reproducibility."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
import numpy as np

from common import (
    ALL_FEATURES,
    CACHE_DIR,
    CANONICAL_SPLITS,
    ROLLING_SPLITS,
    RUN_DIR,
    build_regressor,
    get_canonical_splits,
    get_rolling_splits,
    load_clean_data,
    regression_metrics,
)


def check_no_nan_inf(obj, path="root") -> list[str]:
    errors = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            errors.extend(check_no_nan_inf(v, f"{path}.{k}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            errors.extend(check_no_nan_inf(v, f"{path}[{i}]"))
    elif isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            errors.append(f"Non-finite float at {path}: {obj}")
    return errors


def main() -> None:
    failures = []

    # 1. File & schema checks
    required_files = [
        RUN_DIR / "plan.md",
        RUN_DIR / "notes.md",
        RUN_DIR / "decisions.md",
        RUN_DIR / "metrics.json",
        CACHE_DIR / "df_clean.pkl",
        CACHE_DIR / "audit.json",
        CACHE_DIR / "tuning.json",
        CACHE_DIR / "rq1.json",
        CACHE_DIR / "rq2.json",
        CACHE_DIR / "rq3.json",
        CACHE_DIR / "rq4.json",
    ]
    for f in required_files:
        if not f.exists():
            failures.append(f"Missing required file: {f}")

    metrics_path = RUN_DIR / "metrics.json"
    metrics = json.loads(metrics_path.read_text())

    required_top_keys = [
        "condition",
        "dataset_summary",
        "splits",
        "models",
        "confidence_intervals",
        "data_efficiency",
        "sensor_reduction",
        "regime_classification",
        "diagnostics",
    ]
    for k in required_top_keys:
        if k not in metrics:
            failures.append(f"Missing top-level key in metrics.json: {k}")

    if metrics.get("condition") != "constrained":
        failures.append(f"Invalid condition: {metrics.get('condition')}")

    nan_errors = check_no_nan_inf(metrics)
    failures.extend(nan_errors)

    # 2. Data cleanliness & daytime filter checks
    df = load_clean_data()
    if (df["G"] < 20.0).any():
        failures.append("Daytime filter violated: found G < 20.0 in df_clean")
    if (df["To"] == 85.0).any() or (df["Tres"] == 85.0).any() or (df["Tres"] == -127.0).any():
        failures.append("Sentinel values (-127 or 85) remain in df_clean")
    if len(df) != metrics["dataset_summary"]["clean_daytime_rows"]:
        failures.append("clean_daytime_rows mismatch between df_clean and metrics.json")

    # 3. Zero temporal leakage & exact split counts
    can = get_canonical_splits(df)
    if can["train"]["ts"].max() >= can["val"]["ts"].min():
        failures.append("Canonical leakage: train.max_ts >= val.min_ts")
    if can["val"]["ts"].max() >= can["test"]["ts"].min():
        failures.append("Canonical leakage: val.max_ts >= test.min_ts")
    for k, sdf in can.items():
        m_split = metrics["splits"]["canonical"][k]
        if len(sdf) != m_split["n_obs"]:
            failures.append(f"Canonical {k} count mismatch: {len(sdf)} vs {m_split['n_obs']}")
        if (m_split["start_date"], m_split["end_date"]) != CANONICAL_SPLITS[k]:
            failures.append(f"Canonical {k} date mismatch")

    roll = get_rolling_splits(df)
    for sp, m_sp in zip(roll, metrics["splits"]["rolling_5splits"]):
        if sp["train"]["ts"].max() >= sp["test"]["ts"].min():
            failures.append(f"Rolling leakage in {sp['name']}: train.max_ts >= test.min_ts")
        if len(sp["train"]) != m_sp["train_n_obs"] or len(sp["test"]) != m_sp["test_n_obs"]:
            failures.append(f"Rolling {sp['name']} count mismatch")

    # 4. Bootstrap CI bounds sanity check
    for model_name, ci_dict in metrics["confidence_intervals"].items():
        for metric_name, vals in ci_dict.items():
            if not (vals["ci_low"] <= vals["point"] <= vals["ci_high"]):
                failures.append(
                    f"CI bound violation for {model_name}.{metric_name}: "
                    f"[{vals['ci_low']}, {vals['ci_high']}] vs {vals['point']}"
                )

    # 5. RQ3 acceptance threshold verification
    for sub_name, info in metrics["sensor_reduction"]["subsets"].items():
        rel_diffs = info["rel_rmse_pct_vs_full9_per_split"]
        expected_pass = sum(1 for d in rel_diffs if d <= 10.0)
        if expected_pass != info["splits_within_10pct"] or (expected_pass == 5) != info["accepted_5of5"]:
            failures.append(f"RQ3 acceptance logic mismatch on {sub_name}")

    # 6. Reproducibility spot-check on canonical xgb_with_ppv
    ref_key = metrics["sensor_reduction"]["reference_full_9_model"]
    arch = ref_key.split("_")[0]
    params = metrics["models"][ref_key]["params"]
    model = build_regressor(arch, params)
    model.fit(can["train"][ALL_FEATURES].to_numpy(), can["train"]["PPVT"].to_numpy())
    pred = model.predict(can["test"][ALL_FEATURES].to_numpy())
    rm = regression_metrics(can["test"]["PPVT"].to_numpy(), pred)
    recorded = metrics["models"][ref_key]["canonical"]["test"]
    if abs(rm["rmse"] - recorded["rmse"]) > 1e-9 or abs(rm["r2"] - recorded["r2"]) > 1e-9:
        failures.append(f"Reproducibility mismatch on {ref_key}: {rm} vs {recorded}")

    if failures:
        print("VERIFICATION FAILED:")
        for f in failures:
            print(f"  - {f}")
        sys.exit(1)

    print("VERIFICATION PASSED: All checks succeeded.")
    print(f"  Clean daytime rows: {len(df)} (G >= 20, sentinels removed)")
    print(
        f"  Canonical counts: train={len(can['train'])}, val={len(can['val'])}, test={len(can['test'])}"
    )
    print(f"  Rolling splits verified: {len(roll)}/5 (zero temporal leakage)")
    print(f"  Reproducibility delta ({ref_key}): |dRMSE|={abs(rm['rmse'] - recorded['rmse']):.2e}")


if __name__ == "__main__":
    main()
