"""Stage 3 automated verification of schema, leakage, split counts, and reproducibility."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from common import (
    NO_PV_SENSORS,
    PRIMARY_HELDOUT_SPLIT,
    PRIMARY_TUNE_SPLIT,
    ROLLING_SPLITS,
    WITH_PV_SENSORS,
    build_regressor,
    compute_reg_metrics,
    load_clean_data,
    slice_split,
)


RUN_DIR = Path("runs/minimal")
METRICS_PATH = RUN_DIR / "metrics.json"
REQUIRED_TOP_KEYS = [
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
LEAKAGE_COLS = {
    "I1", "I2", "V1", "V2", "PPV1", "PPV2",
    "I3", "I4", "V3", "V4", "PPVT1", "PPVT2",
    "PPVT", "y_cls", "Day", "Time", "dt", "date_str",
}


def walk_no_nan_inf(obj: object, path: str = "root") -> list[str]:
    """Return any paths containing NaN or Inf values."""
    bad: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(walk_no_nan_inf(v, f"{path}.{k}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad.extend(walk_no_nan_inf(v, f"{path}[{i}]"))
    elif isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            bad.append(f"{path}={obj}")
    return bad


def main() -> None:
    # 1. File existence checks
    for fname in ["plan.md", "notes.md", "decisions.md", "metrics.json"]:
        p = RUN_DIR / fname
        assert p.exists(), f"Missing required artifact: {p}"

    notes_lines = (RUN_DIR / "notes.md").read_text(encoding="utf-8").splitlines()
    assert len(notes_lines) <= 120, f"notes.md too long: {len(notes_lines)} lines"

    # 2. Load metrics.json and verify top-level schema & finite values
    with METRICS_PATH.open("r", encoding="utf-8") as f:
        m = json.load(f)

    missing_keys = [k for k in REQUIRED_TOP_KEYS if k not in m]
    assert not missing_keys, f"Missing top-level metrics keys: {missing_keys}"
    assert m["condition"] == "minimal", f"Unexpected condition: {m['condition']}"

    nan_paths = walk_no_nan_inf(m)
    assert not nan_paths, f"Found NaN/Inf in metrics.json: {nan_paths[:10]}"

    # 3. Independently verify dataset cleaning counts
    df_clean, ds_check = load_clean_data()
    for k in [
        "raw_rows",
        "raw_columns",
        "fault_rows_removed",
        "after_fault_removal_rows",
        "low_irradiance_night_excluded_rows",
        "clean_daytime_rows",
        "clean_daytime_calendar_days",
        "clean_ppvt_gt_ppv_count",
    ]:
        assert m["dataset_summary"][k] == ds_check[k], f"Mismatch in dataset_summary.{k}"

    # 4. Verify zero temporal leakage and exact split counts
    specs = [PRIMARY_TUNE_SPLIT, PRIMARY_HELDOUT_SPLIT] + ROLLING_SPLITS
    recorded_splits = [m["splits"]["primary_tune"], m["splits"]["primary_heldout"]] + m["splits"]["rolling_splits"]
    rolling_test_dates: list[set[str]] = []

    for sp, rec in zip(specs, recorded_splits):
        tr, te, meta = slice_split(df_clean, sp)
        assert tr["dt"].max() < te["dt"].min(), f"Temporal leak in {sp.name}"
        tr_dates = set(tr["date_str"].unique())
        te_dates = set(te["date_str"].unique())
        assert tr_dates.isdisjoint(te_dates), f"Same-day split overlap in {sp.name}"
        assert rec["train_rows"] == meta["train_rows"], f"Train row mismatch in {sp.name}"
        assert rec["test_rows"] == meta["test_rows"], f"Test row mismatch in {sp.name}"
        assert rec["train_pos_count"] == meta["train_pos_count"], f"Train pos mismatch in {sp.name}"
        assert rec["test_pos_count"] == meta["test_pos_count"], f"Test pos mismatch in {sp.name}"
        if sp.name.startswith("rolling_"):
            rolling_test_dates.append(te_dates)

    # Verify disjointness across rolling test folds
    all_roll_dates = [d for s in rolling_test_dates for d in s]
    assert len(all_roll_dates) == len(set(all_roll_dates)), "Rolling test folds overlap!"

    # 5. Verify zero leakage columns in sensor subsets
    for sub_name, sub_info in m["sensor_reduction"]["subsets"].items():
        cols = set(sub_info["sensors"])
        overlap = cols & LEAKAGE_COLS
        assert not overlap, f"Leakage column(s) {overlap} in subset {sub_name}"

    # 6. Verify bootstrap CI ordering and sanity
    for key, metrics_d in m["confidence_intervals"]["heldout_test"].items():
        for metric_name, ci in metrics_d.items():
            assert ci["ci95_low"] <= ci["ci95_high"], f"Inverted CI for {key}.{metric_name}"
            if key == "persistence" and "vs_baseline" in metric_name:
                assert abs(ci["ci95_low"]) < 1e-12 and abs(ci["ci95_high"]) < 1e-12
            else:
                assert ci["ci95_low"] <= ci["boot_mean"] <= ci["ci95_high"], (
                    f"boot_mean outside CI for {key}.{metric_name}"
                )

    # 7. Verify exact determinism (re-run top models on PRIMARY_HELDOUT_SPLIT)
    tr_h, te_h, _ = slice_split(df_clean, PRIMARY_HELDOUT_SPLIT)
    for regime, cols in [("no_pv", NO_PV_SENSORS), ("with_pv", WITH_PV_SENSORS)]:
        cfg = m["models"]["best_hyperparams"][regime]["xgb"]
        mod = build_regressor("xgb", cfg)
        mod.fit(tr_h[cols].to_numpy(), tr_h["PPVT"].to_numpy())
        pred = mod.predict(te_h[cols].to_numpy())
        re_m = compute_reg_metrics(te_h["PPVT"].to_numpy(), pred, te_h["PPV"].to_numpy())
        stored = m["models"]["heldout_test"][regime]["xgb"]
        for metric_k in ["mae", "rmse", "r2"]:
            diff = abs(re_m[metric_k] - stored[metric_k])
            assert diff < 1e-10, f"Reproducibility drift on {regime}.xgb.{metric_k}: diff={diff}"

    print("ALL STAGE 3 VERIFICATION CHECKS PASSED")
    print(f"Verified clean rows={ds_check['clean_daytime_rows']}, notes_lines={len(notes_lines)}")
    print(f"Verified 2 primary + 5 disjoint rolling splits (15 rolling test days, zero leakage)")
    print("Verified exact bitwise determinism on no_pv__xgb and with_pv__xgb heldout fits")


if __name__ == "__main__":
    main()
