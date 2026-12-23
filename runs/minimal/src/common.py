"""Shared data loading, splitting, modeling, metrics, and bootstrap utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor


RANDOM_STATE = 42
DATA_PATH = Path("data/data_pvt.csv")

NO_PV_SENSORS = ["Tamb", "Tboiler", "To", "Tres", "Ti", "G", "mdot", "Vwind"]
WITH_PV_SENSORS = NO_PV_SENSORS + ["PPV"]

NO_PV_ENG_EXTRA = ["dT_col", "T_fluid_mean", "dT_fluid_amb", "q_thermal", "G_x_dT25"]
NO_PV_ENG_FEATURES = NO_PV_SENSORS + NO_PV_ENG_EXTRA
WITH_PV_ENG_FEATURES = WITH_PV_SENSORS + NO_PV_ENG_EXTRA


@dataclass(frozen=True)
class SplitSpec:
    name: str
    train_start: str
    train_end: str
    test_start: str
    test_end: str


PRIMARY_TUNE_SPLIT = SplitSpec(
    name="primary_tune",
    train_start="2024-09-30",
    train_end="2024-10-12",
    test_start="2024-10-13",
    test_end="2024-10-15",
)

PRIMARY_HELDOUT_SPLIT = SplitSpec(
    name="primary_heldout",
    train_start="2024-09-30",
    train_end="2024-10-15",
    test_start="2024-10-16",
    test_end="2024-10-20",
)

ROLLING_SPLITS = [
    SplitSpec("rolling_1", "2024-09-30", "2024-10-05", "2024-10-06", "2024-10-08"),
    SplitSpec("rolling_2", "2024-09-30", "2024-10-08", "2024-10-09", "2024-10-11"),
    SplitSpec("rolling_3", "2024-09-30", "2024-10-11", "2024-10-12", "2024-10-14"),
    SplitSpec("rolling_4", "2024-09-30", "2024-10-14", "2024-10-15", "2024-10-17"),
    SplitSpec("rolling_5", "2024-09-30", "2024-10-17", "2024-10-18", "2024-10-20"),
]


def load_clean_data(path: Path = DATA_PATH) -> tuple[pd.DataFrame, dict]:
    """Load raw CSV, fix headers, remove DS18B20 faults, and filter to active daytime (G > 20)."""
    raw = pd.read_csv(path)
    raw_rows = int(len(raw))
    raw_cols = int(raw.shape[1])

    df = raw.rename(columns={"#VALUE!": "mdot"}).copy()
    df["dt"] = pd.to_datetime(df["Day"].str.strip() + " " + df["Time"].str.strip(), errors="raise")
    df = df.sort_values("dt").reset_index(drop=True)
    df["date_str"] = df["dt"].dt.strftime("%Y-%m-%d")

    df["PPV"] = (df["PPV1"] + df["PPV2"]) / 2.0
    df["PPVT"] = (df["PPVT1"] + df["PPVT2"]) / 2.0
    df["y_cls"] = (df["PPVT"] > df["PPV"]).astype(int)

    # DS18B20 error codes (-127C disconnected, 85C power-on reset)
    fault_mask = (df["Tres"] <= -100.0) | (df["Tres"] == 85.0) | (df["To"] == 85.0)
    n_faults = int(fault_mask.sum())
    df_valid = df.loc[~fault_mask].copy()
    n_after_faults = int(len(df_valid))

    # Active daytime filter: G > 20 W/m^2
    day_mask = df_valid["G"] > 20.0
    n_excluded_night_twilight = int((~day_mask).sum())
    df_clean = df_valid.loc[day_mask].reset_index(drop=True)

    # Row-wise physical features derived strictly from environmental/thermal/hydraulic sensors
    df_clean["dT_col"] = df_clean["To"] - df_clean["Ti"]
    df_clean["T_fluid_mean"] = 0.5 * (df_clean["To"] + df_clean["Ti"])
    df_clean["dT_fluid_amb"] = df_clean["T_fluid_mean"] - df_clean["Tamb"]
    df_clean["q_thermal"] = df_clean["mdot"] * df_clean["dT_col"]
    df_clean["G_x_dT25"] = df_clean["G"] * (df_clean["T_fluid_mean"] - 25.0)
    df_clean["hour_float"] = df_clean["dt"].dt.hour + df_clean["dt"].dt.minute / 60.0
    df_clean["pv_pair_imbalance"] = (df_clean["PPV1"] - df_clean["PPV2"]).abs()

    summary = {
        "raw_rows": raw_rows,
        "raw_columns": raw_cols,
        "fault_rows_removed": n_faults,
        "fault_breakdown": {
            "Tres_le_m100": int((df["Tres"] <= -100.0).sum()),
            "Tres_eq_85": int((df["Tres"] == 85.0).sum()),
            "To_eq_85": int((df["To"] == 85.0).sum()),
        },
        "after_fault_removal_rows": n_after_faults,
        "low_irradiance_night_excluded_rows": n_excluded_night_twilight,
        "clean_daytime_rows": int(len(df_clean)),
        "clean_daytime_calendar_days": int(df_clean["date_str"].nunique()),
        "raw_time_bounds": [str(df["dt"].min()), str(df["dt"].max())],
        "clean_time_bounds": [str(df_clean["dt"].min()), str(df_clean["dt"].max())],
        "clean_ppvt_gt_ppv_count": int(df_clean["y_cls"].sum()),
        "clean_ppvt_gt_ppv_rate": float(df_clean["y_cls"].mean()),
    }
    return df_clean, summary


def slice_split(df: pd.DataFrame, spec: SplitSpec) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Slice chronological train/test partitions strictly by calendar date boundaries."""
    tr_mask = (df["date_str"] >= spec.train_start) & (df["date_str"] <= spec.train_end)
    te_mask = (df["date_str"] >= spec.test_start) & (df["date_str"] <= spec.test_end)
    tr = df.loc[tr_mask].reset_index(drop=True)
    te = df.loc[te_mask].reset_index(drop=True)
    assert tr["dt"].max() < te["dt"].min(), f"Chronological violation in {spec.name}"
    meta = {
        "name": spec.name,
        "train_dates": [spec.train_start, spec.train_end],
        "test_dates": [spec.test_start, spec.test_end],
        "train_time_bounds": [str(tr["dt"].min()), str(tr["dt"].max())],
        "test_time_bounds": [str(te["dt"].min()), str(te["dt"].max())],
        "train_rows": int(len(tr)),
        "test_rows": int(len(te)),
        "train_pos_count": int(tr["y_cls"].sum()),
        "train_pos_rate": float(tr["y_cls"].mean()),
        "test_pos_count": int(te["y_cls"].sum()),
        "test_pos_rate": float(te["y_cls"].mean()),
    }
    return tr, te, meta


def build_regressor(model_name: str, params: dict) -> object:
    """Instantiate an allowed regression model with deterministic seed."""
    if model_name == "ridge":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=float(params["alpha"]))),
        ])
    if model_name == "rf":
        return RandomForestRegressor(
            n_estimators=int(params.get("n_estimators", 200)),
            max_depth=params.get("max_depth", None),
            min_samples_leaf=int(params.get("min_samples_leaf", 2)),
            random_state=RANDOM_STATE,
            n_jobs=1,
        )
    if model_name == "xgb":
        return XGBRegressor(
            n_estimators=int(params.get("n_estimators", 300)),
            max_depth=int(params.get("max_depth", 5)),
            learning_rate=float(params.get("learning_rate", 0.05)),
            subsample=float(params.get("subsample", 0.8)),
            colsample_bytree=float(params.get("colsample_bytree", 0.8)),
            reg_lambda=float(params.get("reg_lambda", 1.0)),
            random_state=RANDOM_STATE,
            n_jobs=1,
            tree_method="hist",
        )
    raise ValueError(f"Unknown regressor: {model_name}")


def build_classifier(model_name: str, params: dict, scale_pos_weight: float = 1.0) -> object:
    """Instantiate an allowed classifier with class balancing and deterministic seed."""
    if model_name == "logreg":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                C=float(params.get("C", 1.0)),
                class_weight="balanced",
                max_iter=2000,
                random_state=RANDOM_STATE,
            )),
        ])
    if model_name == "rf":
        return RandomForestClassifier(
            n_estimators=int(params.get("n_estimators", 200)),
            max_depth=params.get("max_depth", None),
            min_samples_leaf=int(params.get("min_samples_leaf", 5)),
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=1,
        )
    if model_name == "xgb":
        return XGBClassifier(
            n_estimators=int(params.get("n_estimators", 300)),
            max_depth=int(params.get("max_depth", 4)),
            learning_rate=float(params.get("learning_rate", 0.05)),
            subsample=float(params.get("subsample", 0.8)),
            colsample_bytree=float(params.get("colsample_bytree", 0.8)),
            scale_pos_weight=float(scale_pos_weight),
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=1,
            tree_method="hist",
        )
    raise ValueError(f"Unknown classifier: {model_name}")


def compute_reg_metrics(y_true: np.ndarray, y_pred: np.ndarray, baseline_pred: np.ndarray) -> dict:
    """Compute MAE, RMSE, R2, and absolute/relative deltas vs persistence baseline."""
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    base_rmse = float(root_mean_squared_error(y_true, baseline_pred))
    base_mae = float(mean_absolute_error(y_true, baseline_pred))
    delta_rmse = rmse - base_rmse  # negative means improvement over baseline
    rel_rmse_pct = (delta_rmse / base_rmse) * 100.0
    return {
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "delta_mae_vs_baseline": mae - base_mae,
        "delta_rmse_vs_baseline": delta_rmse,
        "rel_rmse_pct_vs_baseline": rel_rmse_pct,
        "abs_rmse_improvement": -delta_rmse,
        "rel_rmse_improvement_pct": -rel_rmse_pct,
    }


def compute_cls_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict:
    """Compute required classification metrics (positive class = 1: PPVT > PPV)."""
    return {
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "pos_rate_true": float(np.mean(y_true)),
        "pos_rate_pred": float(np.mean(y_pred)),
    }


def same_day_block_starts(date_series: pd.Series, block_len: int) -> np.ndarray:
    """Return all valid contiguous start indices of length block_len within single calendar days."""
    starts: list[int] = []
    dates = date_series.to_numpy()
    n = len(dates)
    idx = 0
    while idx < n:
        end = idx
        while end < n and dates[end] == dates[idx]:
            end += 1
        day_len = end - idx
        if day_len >= block_len:
            starts.extend(range(idx, end - block_len + 1))
        else:
            starts.append(idx)
        idx = end
    return np.asarray(starts, dtype=np.int64)


def paired_block_bootstrap(
    date_series: pd.Series,
    metric_fn: Callable[[np.ndarray], dict[str, float]],
    block_len: int = 60,
    n_boot: int = 1000,
    seed: int = RANDOM_STATE,
) -> dict[str, dict[str, float]]:
    """Run paired same-day moving-block bootstrap returning mean, std, and 95% percentile CIs."""
    n = len(date_series)
    valid_starts = same_day_block_starts(date_series, block_len)
    n_blocks = int(np.ceil(n / block_len))
    rng = np.random.RandomState(seed)

    records: list[dict[str, float]] = []
    for _ in range(n_boot):
        chosen = rng.choice(valid_starts, size=n_blocks, replace=True)
        boot_idx = np.concatenate([np.arange(s, min(s + block_len, n)) for s in chosen])[:n]
        records.append(metric_fn(boot_idx))

    keys = list(records[0].keys())
    out: dict[str, dict[str, float]] = {}
    for k in keys:
        vals = np.asarray([r[k] for r in records], dtype=float)
        vals = vals[~np.isnan(vals)]
        out[k] = {
            "boot_mean": float(np.mean(vals)),
            "boot_std": float(np.std(vals, ddof=1)),
            "ci95_low": float(np.percentile(vals, 2.5)),
            "ci95_high": float(np.percentile(vals, 97.5)),
        }
    return out


def summarize_rolling(values: list[float]) -> dict:
    """Compute mean, std, and Student-t 95% CI across K rolling splits."""
    arr = np.asarray(values, dtype=float)
    k = len(arr)
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if k > 1 else 0.0
    se = sd / np.sqrt(k) if k > 1 else 0.0
    t_crit = float(stats.t.ppf(0.975, df=k - 1)) if k > 1 else 0.0
    half = t_crit * se
    return {
        "mean": mean,
        "std": sd,
        "ci95_halfwidth": float(half),
        "ci95_low": float(mean - half),
        "ci95_high": float(mean + half),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "per_split": [float(v) for v in arr],
    }
