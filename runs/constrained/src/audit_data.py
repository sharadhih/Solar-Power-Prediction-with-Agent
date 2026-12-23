"""Stage 0: Audit data/data_pvt.csv schema, anomalies, cadence, and split counts."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
DATA_PATH = ROOT / "data" / "data_pvt.csv"
CACHE_DIR = Path(__file__).resolve().parents[1] / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    df = pd.read_csv(DATA_PATH, low_memory=False)
    print(f"Raw shape: {df.shape}")
    print(f"Columns ({len(df.columns)}): {list(df.columns)}")
    print("Dtypes:")
    for c in df.columns:
        print(f"  {c}: {df[c].dtype}")

    # Missing and non-numeric checks
    print("\nMissing values per column:")
    na_counts = df.isna().sum()
    for c, cnt in na_counts.items():
        if cnt > 0:
            print(f"  {c}: {cnt}")
    if na_counts.sum() == 0:
        print("  None")

    # Check non-numeric strings in numeric-expected columns
    num_cols = [c for c in df.columns if c not in ("Day", "Time")]
    non_numeric = {}
    for c in num_cols:
        coerced = pd.to_numeric(df[c], errors="coerce")
        bad_mask = coerced.isna() & df[c].notna()
        if bad_mask.any():
            non_numeric[c] = {
                "count": int(bad_mask.sum()),
                "examples": df.loc[bad_mask, c].unique()[:5].tolist(),
            }
    print(f"\nNon-numeric entries in numeric columns: {non_numeric}")

    # Parse timestamps
    ts_str = df["Day"].astype(str).str.strip() + " " + df["Time"].astype(str).str.strip()
    ts = pd.to_datetime(ts_str, errors="coerce")
    bad_ts = int(ts.isna().sum())
    print(f"\nUnparseable timestamps: {bad_ts}")
    df["_ts"] = ts
    df["_date"] = ts.dt.strftime("%Y-%m-%d")

    is_monotonic = bool(ts.is_monotonic_increasing)
    dup_ts = int(ts.duplicated().sum())
    dup_rows = int(df.duplicated(subset=df.columns[:-2]).sum())
    print(f"Monotonic timestamps: {is_monotonic}, Duplicate timestamps: {dup_ts}, Exact duplicate rows: {dup_rows}")
    print(f"Time bounds: {ts.min()} -> {ts.max()}")

    # Cadence & gaps
    diffs = ts.sort_values().diff().dropna().dt.total_seconds()
    print(f"Cadence seconds value counts (top 10):\n{diffs.value_counts().head(10).to_dict()}")
    gaps = diffs[diffs > 60]
    print(f"Gaps > 60s count: {len(gaps)}, max gap (min): {diffs.max() / 60:.2f}")

    # Convert numeric columns
    num_df = df[num_cols].apply(pd.to_numeric, errors="coerce")
    print("\nNumeric summary (min, p01, median, p99, max, neg_count, zero_count):")
    for c in num_cols:
        s = num_df[c].dropna()
        neg = int((s < 0).sum())
        zero = int((s == 0).sum())
        print(
            f"  {c:8s}: min={s.min():.4f}, p01={s.quantile(0.01):.4f}, "
            f"med={s.median():.4f}, p99={s.quantile(0.99):.4f}, max={s.max():.4f}, "
            f"neg={neg}, zero={zero}"
        )

    # Targets & daytime G >= 20
    num_df["PPVT"] = (num_df["PPVT1"] + num_df["PPVT2"]) / 2.0
    num_df["PPV"] = (num_df["PPV1"] + num_df["PPV2"]) / 2.0
    num_df["_date"] = df["_date"]
    num_df["_ts"] = df["_ts"]

    daytime_mask = num_df["G"] >= 20.0
    print(f"\nTotal rows: {len(num_df)}, Daytime (G >= 20): {int(daytime_mask.sum())}, Night (G < 20): {int((~daytime_mask).sum())}")

    # Check P = V * I consistency
    for idx in [1, 2]:
        diff_pv = (num_df[f"PPV{idx}"] - num_df[f"V{idx}"] * num_df[f"I{idx}"]).abs()
        print(f"Max |PPV{idx} - V{idx}*I{idx}|: {diff_pv.max():.4f}, median: {diff_pv.median():.4f}")
    for idx in [1, 2]:
        v_col, i_col = f"V{idx+2}", f"I{idx+2}"
        diff_pvt = (num_df[f"PPVT{idx}"] - num_df[v_col] * num_df[i_col]).abs()
        print(f"Max |PPVT{idx} - {v_col}*{i_col}|: {diff_pvt.max():.4f}, median: {diff_pvt.median():.4f}")

    # Daily counts
    daily = num_df.groupby("_date").agg(
        total=("G", "size"),
        daytime=("G", lambda s: int((s >= 20.0).sum())),
        g_max=("G", "max"),
        ppvt_min=("PPVT", "min"),
        ppvt_max=("PPVT", "max"),
    )
    print("\nDaily counts (total / daytime):")
    for dt, row in daily.iterrows():
        print(f"  {dt}: total={int(row['total'])}, daytime={int(row['daytime'])}, Gmax={row['g_max']:.1f}, PPVT=[{row['ppvt_min']:.2f}, {row['ppvt_max']:.2f}]")

    # Daytime target & regime stats
    dt_df = num_df.loc[daytime_mask].copy()
    regime = dt_df["PPVT"] > dt_df["PPV"]
    print(f"\nDaytime PPVT > PPV: {int(regime.sum())} / {len(dt_df)} ({regime.mean()*100:.2f}%)")
    print(f"Daytime negative values check:")
    for c in num_cols + ["PPVT", "PPV"]:
        neg = int((dt_df[c] < 0).sum())
        if neg > 0:
            print(f"  {c}: {neg} negative rows (min={dt_df[c].min():.4f})")

    # Check canonical & rolling splits counts
    def count_range(d0: str, d1: str) -> tuple[int, int]:
        m = (num_df["_date"] >= d0) & (num_df["_date"] <= d1)
        return int(m.sum()), int((m & daytime_mask).sum())

    print("\nCanonical split counts (raw / daytime):")
    for name, a, b in [
        ("train", "2024-09-30", "2024-10-12"),
        ("val", "2024-10-13", "2024-10-15"),
        ("test", "2024-10-16", "2024-10-20"),
    ]:
        r, d = count_range(a, b)
        print(f"  {name} [{a}..{b}]: raw={r}, daytime={d}")

    rolling = [
        ("split_1", "2024-10-01", "2024-10-10", "2024-10-11", "2024-10-13"),
        ("split_2", "2024-10-02", "2024-10-11", "2024-10-12", "2024-10-14"),
        ("split_3", "2024-10-04", "2024-10-13", "2024-10-14", "2024-10-16"),
        ("split_4", "2024-10-06", "2024-10-15", "2024-10-16", "2024-10-18"),
        ("split_5", "2024-10-07", "2024-10-16", "2024-10-17", "2024-10-19"),
    ]
    print("\nRolling split counts (raw / daytime):")
    for name, tr0, tr1, te0, te1 in rolling:
        tr_r, tr_d = count_range(tr0, tr1)
        te_r, te_d = count_range(te0, te1)
        print(f"  {name}: train [{tr0}..{tr1}] raw={tr_r}, day={tr_d} | test [{te0}..{te1}] raw={te_r}, day={te_d}")

    # Check suspicious sensors / outliers in daytime
    print("\nDaytime extreme/anomalous checks:")
    for c in ["Tamb", "Tboiler", "To", "Tres", "Ti", "G", "#VALUE!", "Vwind", "PPVT", "PPV"]:
        s = dt_df[c]
        print(f"  {c:8s}: min={s.min():.4f}, q001={s.quantile(0.001):.4f}, q999={s.quantile(0.999):.4f}, max={s.max():.4f}")

    # DS18B20 sentinel checks (-127, 85) and daytime zero PPVT
    print("\nSentinel temperature values (-127 or 85.0) across all rows vs daytime:")
    for c in ["Tamb", "Tboiler", "To", "Tres", "Ti"]:
        m127_all = int((num_df[c] == -127.0).sum())
        m85_all = int((num_df[c] == 85.0).sum())
        m127_day = int((dt_df[c] == -127.0).sum())
        m85_day = int((dt_df[c] == 85.0).sum())
        if m127_all or m85_all:
            print(f"  {c:8s}: -127 all={m127_all} (day={m127_day}), 85.0 all={m85_all} (day={m85_day})")

    ppvt_zero_day = dt_df[dt_df["PPVT"] == 0.0]
    print(f"Daytime rows with PPVT == 0: {len(ppvt_zero_day)} (G range: {ppvt_zero_day['G'].min() if len(ppvt_zero_day) else 'NA'}..{ppvt_zero_day['G'].max() if len(ppvt_zero_day) else 'NA'})")
    if len(ppvt_zero_day) > 0:
        print(f"  Dates of PPVT==0 in daytime: {ppvt_zero_day['_date'].value_counts().to_dict()}")

    # Check sensor correlations in daytime (excluding sentinel -127/85)
    clean_mask = (dt_df["Tres"] > 0) & (dt_df["Tres"] < 80) & (dt_df["To"] < 80)
    print(f"\nDaytime rows after removing To/Tres sentinels (-127, 85): {int(clean_mask.sum())} / {len(dt_df)} (removed {int((~clean_mask).sum())})")
    feats = ["Tamb", "Tboiler", "To", "Tres", "Ti", "G", "#VALUE!", "Vwind", "PPV"]
    corr = dt_df.loc[clean_mask, feats + ["PPVT"]].corr()
    print("\nPearson corr with PPVT (cleaned daytime):")
    print(corr["PPVT"].round(4).to_dict())
    print("\nHigh collinearity pairs (|r| >= 0.75) among 9 predictors:")
    for i, a in enumerate(feats):
        for b in feats[i+1:]:
            r = corr.loc[a, b]
            if abs(r) >= 0.75:
                print(f"  {a} <-> {b}: r={r:.4f}")

    # Autocorrelation of (PPVT - PPV) and PPVT in daytime
    s_diff = (dt_df.loc[clean_mask, "PPVT"] - dt_df.loc[clean_mask, "PPV"])
    for lag in [1, 5, 15, 30, 60, 120]:
        print(f"  ACF lag {lag:3d} min -> PPVT: {dt_df.loc[clean_mask, 'PPVT'].autocorr(lag):.4f}, (PPVT-PPV): {s_diff.autocorr(lag):.4f}")

    # Save lightweight audit json
    audit_summary = {
        "raw_rows": int(len(df)),
        "raw_cols": int(len(df.columns)),
        "daytime_rows": int(daytime_mask.sum()),
        "night_rows": int((~daytime_mask).sum()),
        "sentinel_removed_daytime": int((~clean_mask).sum()),
        "clean_daytime_rows": int(clean_mask.sum()),
        "bad_timestamps": bad_ts,
        "dup_timestamps": dup_ts,
        "is_monotonic": is_monotonic,
        "non_numeric": non_numeric,
        "time_min": str(ts.min()),
        "time_max": str(ts.max()),
        "daytime_regime_positive": int(regime.sum()),
        "daytime_regime_rate": float(regime.mean()),
    }
    (CACHE_DIR / "audit.json").write_text(json.dumps(audit_summary, indent=2))


if __name__ == "__main__":
    main()
