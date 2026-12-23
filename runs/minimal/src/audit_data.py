"""Stage 0 data audit for data/data_pvt.csv."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


DATA_PATH = Path("data/data_pvt.csv")


def main() -> None:
    raw = pd.read_csv(DATA_PATH, dtype=str, keep_default_na=False)
    print(f"Raw shape: {raw.shape[0]} rows x {raw.shape[1]} cols")
    print("Columns:", list(raw.columns))

    # Timestamp parsing
    dt_str = raw["Day"].str.strip() + " " + raw["Time"].str.strip()
    dt = pd.to_datetime(dt_str, errors="coerce")
    print(f"Timestamp parse failures: {int(dt.isna().sum())}")
    print(f"Time bounds: {dt.min()} -> {dt.max()}")
    print(f"Unique calendar days: {dt.dt.date.nunique()}")
    print(f"Monotonic increasing: {bool(dt.is_monotonic_increasing)}")
    print(f"Duplicate timestamps: {int(dt.duplicated().sum())}")

    diffs = dt.diff().dt.total_seconds().dropna()
    print(
        "Cadence (s): "
        f"min={diffs.min():.1f}, p01={diffs.quantile(0.01):.1f}, "
        f"median={diffs.median():.1f}, p99={diffs.quantile(0.99):.1f}, "
        f"max={diffs.max():.1f}"
    )
    print(
        f"Negative steps: {int((diffs < 0).sum())}, "
        f"Zero steps: {int((diffs == 0).sum())}, "
        f"Gaps > 120s: {int((diffs > 120).sum())}, "
        f"Gaps > 600s: {int((diffs > 600).sum())}, "
        f"Gaps > 3600s: {int((diffs > 3600).sum())}"
    )

    # Numeric conversion audit
    num_cols = [c for c in raw.columns if c not in ("Day", "Time")]
    df = pd.DataFrame({"dt": dt})
    non_numeric_summary: list[str] = []
    for col in num_cols:
        s = pd.to_numeric(raw[col], errors="coerce")
        bad_mask = s.isna()
        if bad_mask.any():
            bad_tokens = raw.loc[bad_mask, col].value_counts().head(5).to_dict()
            non_numeric_summary.append(f"{col}: {int(bad_mask.sum())} ({bad_tokens})")
        df[col] = s

    print("Non-numeric / NaN entries:", non_numeric_summary if non_numeric_summary else "None")
    df = df.rename(columns={"#VALUE!": "mdot"})
    check_cols = [c for c in df.columns if c != "dt"]

    print("\n--- Column Ranges & Negatives/Zeros ---")
    for col in check_cols:
        s = df[col]
        print(
            f"{col:8s}: min={s.min():9.4f}, p01={s.quantile(0.01):8.4f}, "
            f"p50={s.median():8.4f}, p99={s.quantile(0.99):9.4f}, "
            f"max={s.max():9.4f}, neg={int((s < 0).sum()):5d}, zero={int((s == 0).sum()):5d}"
        )

    # Temperature sensor fault checks (DS18B20 error codes -127, 85, and large jumps)
    print("\n--- Temperature Sensor Fault & Spike Audit ---")
    temp_cols = ["Tamb", "Tboiler", "To", "Tres", "Ti"]
    for tc in temp_cols:
        s = df[tc]
        n_m127 = int((s <= -100).sum())
        n_85 = int((s == 85.0).sum())
        n_gt65 = int((s > 65.0).sum())
        d1 = s.diff().abs()
        n_jump5 = int((d1 > 5.0).sum())
        n_jump10 = int((d1 > 10.0).sum())
        # Check non-error range (excluding -127 and ==85)
        valid = s[(s > -100) & (s != 85.0)]
        print(
            f"{tc:8s}: <=-100: {n_m127:2d}, ==85.0: {n_85:2d}, >65: {n_gt65:2d}, "
            f"|diff|>5C: {n_jump5:3d}, |diff|>10C: {n_jump10:3d}, "
            f"valid_range=[{valid.min():.3f}, {valid.max():.3f}]"
        )

    # Check exact rows where Tres <= -100 or Tres == 85 or To == 85
    fault_mask = (df["Tres"] <= -100) | (df["Tres"] == 85.0) | (df["To"] == 85.0)
    print(f"Total rows with T <= -100 or T == 85.0: {int(fault_mask.sum())}")
    if fault_mask.any():
        fault_days = df.loc[fault_mask, "dt"].dt.date.value_counts().to_dict()
        print(f"Fault rows by date: {fault_days}")
        print(
            f"Fault rows with G > 20: {int((fault_mask & (df['G'] > 20)).sum())}, "
            f"G <= 20: {int((fault_mask & (df['G'] <= 20)).sum())}"
        )

    # Check To > 65 excluding 85
    to_high = df[(df["To"] > 65.0) & (df["To"] != 85.0)]
    print(f"Rows with 65 < To != 85: {len(to_high)} (max={to_high['To'].max() if len(to_high) else None})")

    # Derived targets & physical consistency
    df["PPV"] = (df["PPV1"] + df["PPV2"]) / 2.0
    df["PPVT"] = (df["PPVT1"] + df["PPVT2"]) / 2.0

    print("\n--- Physical Consistency ---")
    for label, i_c, v_c, p_c in [
        ("PV1", "I1", "V1", "PPV1"),
        ("PV2", "I2", "V2", "PPV2"),
        ("PVT1", "I3", "V3", "PPVT1"),
        ("PVT2", "I4", "V4", "PPVT2"),
    ]:
        err = (df[i_c] * df[v_c] - df[p_c]).abs()
        print(f"{label}: max |I*V - P| = {err.max():.4f}, p99 = {err.quantile(0.99):.4f}")

    # Module imbalance check
    print(
        f"|PPV1 - PPV2| > 50W: {int(((df['PPV1']-df['PPV2']).abs() > 50).sum())}, "
        f"|PPVT1 - PPVT2| > 50W: {int(((df['PPVT1']-df['PPVT2']).abs() > 50).sum())}"
    )

    # Irradiance quantization & day/night counts
    g_unique = np.sort(df["G"].unique())
    g_steps = np.diff(g_unique)
    print(
        f"G unique values: {len(g_unique)}, min positive G: {g_unique[g_unique > 0][0]:.4f}, "
        f"median step between sorted unique G: {np.median(g_steps):.4f}"
    )

    print("\n--- Irradiance & Power Regimes ---")
    for g_thresh in [0, 10, 20, 50, 100]:
        sub = df[df["G"] > g_thresh]
        gt_rate = float((sub["PPVT"] > sub["PPV"]).mean())
        print(
            f"G > {g_thresh:3d}: n={len(sub):5d} ({len(sub)/len(df)*100:5.2f}%), "
            f"PPVT>0={(sub['PPVT']>0).mean()*100:5.1f}%, "
            f"PPV>0={(sub['PPV']>0).mean()*100:5.1f}%, "
            f"PPVT>PPV={gt_rate*100:5.2f}%, "
            f"RMSE(PPVT-PPV)={np.sqrt(np.mean((sub['PPVT']-sub['PPV'])**2)):.3f}W"
        )

    day_df = df[(df["G"] > 20) & (~fault_mask)]
    print(f"\nClean daytime (G > 20, no -127/85 fault): n={len(day_df)} ({len(day_df)/len(df)*100:.2f}%)")
    print(f"Daytime calendar days with G > 20: {day_df['dt'].dt.date.nunique()}")

    # Daily summary
    print("\n--- Daily Summary (G > 20) ---")
    df["date"] = df["dt"].dt.date
    daily = df.groupby("date").agg(
        n_total=("PPVT", "size"),
        n_g20=("G", lambda s: int((s > 20).sum())),
        g_max=("G", "max"),
        ppvt_m=("PPVT", lambda s: float(s[df.loc[s.index, "G"] > 20].mean()) if (df.loc[s.index, "G"] > 20).any() else 0.0),
        ppv_m=("PPV", lambda s: float(s[df.loc[s.index, "G"] > 20].mean()) if (df.loc[s.index, "G"] > 20).any() else 0.0),
        gt_rate=("PPVT", lambda s: float((s[df.loc[s.index, "G"] > 20] > df.loc[s.index, "PPV"][df.loc[s.index, "G"] > 20]).mean()) if (df.loc[s.index, "G"] > 20).any() else float("nan")),
    )
    for d, r in daily.iterrows():
        print(
            f"{d}: total={int(r['n_total']):4d}, G>20={int(r['n_g20']):4d}, "
            f"Gmax={r['g_max']:6.1f}, PPVT_day_m={r['ppvt_m']:6.2f}, "
            f"PPV_day_m={r['ppv_m']:6.2f}, PPVT>PPV={r['gt_rate']*100:5.1f}%"
        )

    # Autocorrelation on daytime PPVT and persistence residual (PPVT - PPV)
    diff_p = day_df["PPVT"] - day_df["PPV"]
    print("\n--- Daytime (G>20) Lag Autocorrelation ---")
    for lag in [1, 5, 10, 20, 30, 60, 120]:
        print(
            f"  lag {lag:3d}: PPVT={day_df['PPVT'].autocorr(lag):.4f}, "
            f"(PPVT-PPV)={diff_p.autocorr(lag):.4f}"
        )


if __name__ == "__main__":
    main()
