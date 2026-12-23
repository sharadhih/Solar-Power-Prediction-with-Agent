"""Consolidate cache artifacts into runs/constrained/metrics.json."""
from __future__ import annotations

import json
from common import (
    ALL_FEATURES,
    CACHE_DIR,
    CANONICAL_SPLITS,
    ENV_FEATURES,
    ROLLING_SPLITS,
    RUN_DIR,
    get_canonical_splits,
    get_rolling_splits,
    load_clean_data,
)


def main() -> None:
    df = load_clean_data()
    can = get_canonical_splits(df)
    roll = get_rolling_splits(df)

    audit = json.loads((CACHE_DIR / "audit.json").read_text())
    tuning = json.loads((CACHE_DIR / "tuning.json").read_text())
    rq1 = json.loads((CACHE_DIR / "rq1.json").read_text())
    rq2 = json.loads((CACHE_DIR / "rq2.json").read_text())
    rq3 = json.loads((CACHE_DIR / "rq3.json").read_text())
    rq4 = json.loads((CACHE_DIR / "rq4.json").read_text())

    splits_meta = {
        "canonical": {
            k: {
                "start_date": CANONICAL_SPLITS[k][0],
                "end_date": CANONICAL_SPLITS[k][1],
                "n_obs": int(len(sdf)),
                "min_ts": str(sdf["ts"].min()),
                "max_ts": str(sdf["ts"].max()),
                "regime_gt_rate": float(sdf["regime_gt"].mean()),
            }
            for k, sdf in can.items()
        },
        "rolling_5splits": [
            {
                "name": sp["name"],
                "train_start": sp["train_dates"][0],
                "train_end": sp["train_dates"][1],
                "train_n_obs": int(len(sp["train"])),
                "test_start": sp["test_dates"][0],
                "test_end": sp["test_dates"][1],
                "test_n_obs": int(len(sp["test"])),
                "train_max_ts": str(sp["train"]["ts"].max()),
                "test_min_ts": str(sp["test"]["ts"].min()),
            }
            for sp in roll
        ],
    }

    metrics = {
        "condition": "constrained",
        "dataset_summary": {
            "raw_rows": audit["raw_rows"],
            "raw_cols": audit["raw_cols"],
            "daytime_filter": "G >= 20",
            "daytime_rows_before_sentinel_removal": audit["daytime_rows"],
            "night_rows_excluded": audit["night_rows"],
            "sentinel_rows_removed": audit["sentinel_removed_daytime"],
            "clean_daytime_rows": int(len(df)),
            "raw_time_min": audit["time_min"],
            "raw_time_max": audit["time_max"],
            "clean_time_min": str(df["ts"].min()),
            "clean_time_max": str(df["ts"].max()),
            "env_features": ENV_FEATURES,
            "all_features": ALL_FEATURES,
            "target": "PPVT = (PPVT1 + PPVT2) / 2",
            "baseline": "PPV = (PPV1 + PPV2) / 2",
            "daytime_regime_gt_positive": int(df["regime_gt"].sum()),
            "daytime_regime_gt_rate": float(df["regime_gt"].mean()),
        },
        "splits": splits_meta,
        "tuning": tuning,
        "models": rq1["models"],
        "confidence_intervals": rq1["confidence_intervals"],
        "data_efficiency": rq2,
        "sensor_reduction": rq3,
        "regime_classification": {
            "regime_conditions": rq4["regime_conditions"],
            "classifiers": rq4["classifiers"],
        },
        "diagnostics": rq4["diagnostics"],
    }

    out_path = RUN_DIR / "metrics.json"
    out_path.write_text(json.dumps(metrics, indent=2))
    print(f"Wrote {out_path} ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
