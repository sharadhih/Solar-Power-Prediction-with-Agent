"""Shared utilities, splits, metrics, and bootstrap helpers for constrained run."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import (
    mean_absolute_error,
    root_mean_squared_error,
    r2_score,
    balanced_accuracy_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor, XGBClassifier

RANDOM_STATE = 42
RUN_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = RUN_DIR.parents[1]
DATA_PATH = ROOT_DIR / "data" / "data_pvt.csv"
CACHE_DIR = RUN_DIR / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

ENV_FEATURES = ["Tamb", "Tboiler", "To", "Tres", "Ti", "G", "m_dot", "Vwind"]
ALL_FEATURES = ENV_FEATURES + ["PPV"]

CLUSTERS = {
    "irradiance_pv": ["G", "PPV"],
    "air_outlet_temp": ["Tamb", "To"],
    "inlet_reservoir_temp": ["Tres", "Ti"],
    "boiler_temp": ["Tboiler"],
    "mass_flow": ["m_dot"],
    "wind_speed": ["Vwind"],
}

CANONICAL_SPLITS = {
    "train": ("2024-09-30", "2024-10-12"),
    "val": ("2024-10-13", "2024-10-15"),
    "test": ("2024-10-16", "2024-10-20"),
}

ROLLING_SPLITS = [
    {"name": "split_1", "train": ("2024-10-01", "2024-10-10"), "test": ("2024-10-11", "2024-10-13")},
    {"name": "split_2", "train": ("2024-10-02", "2024-10-11"), "test": ("2024-10-12", "2024-10-14")},
    {"name": "split_3", "train": ("2024-10-04", "2024-10-13"), "test": ("2024-10-14", "2024-10-16")},
    {"name": "split_4", "train": ("2024-10-06", "2024-10-15"), "test": ("2024-10-16", "2024-10-18")},
    {"name": "split_5", "train": ("2024-10-07", "2024-10-16"), "test": ("2024-10-17", "2024-10-19")},
]


def load_clean_data(force: bool = False) -> pd.DataFrame:
    """Load data_pvt.csv, apply G>=20 daytime filter, rename #VALUE!->m_dot, drop DS18B20 sentinels."""
    cache_file = CACHE_DIR / "df_clean.pkl"
    if cache_file.exists() and not force:
        return pd.read_pickle(cache_file)

    df = pd.read_csv(DATA_PATH, low_memory=False)
    df["ts"] = pd.to_datetime(df["Day"].astype(str).str.strip() + " " + df["Time"].astype(str).str.strip())
    df["date"] = df["ts"].dt.strftime("%Y-%m-%d")
    df = df.rename(columns={"#VALUE!": "m_dot"})

    # Daytime filter strictly G >= 20 W/m^2
    df = df.loc[df["G"] >= 20.0].copy()

    # Remove DS18B20 hardware sentinel errors (-127.0 and 85.0 deg C)
    sentinel_mask = (df["To"] == 85.0) | (df["Tres"] == 85.0) | (df["Tres"] == -127.0)
    df = df.loc[~sentinel_mask].copy()

    df["PPVT"] = (df["PPVT1"] + df["PPVT2"]) / 2.0
    df["PPV"] = (df["PPV1"] + df["PPV2"]) / 2.0
    df["regime_gt"] = (df["PPVT"] > df["PPV"]).astype(int)

    df = df.sort_values("ts").reset_index(drop=True)
    df.to_pickle(cache_file)
    return df


def slice_by_dates(df: pd.DataFrame, start_date: str, end_date: str) -> pd.DataFrame:
    mask = (df["date"] >= start_date) & (df["date"] <= end_date)
    return df.loc[mask].copy()


def get_canonical_splits(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {k: slice_by_dates(df, a, b) for k, (a, b) in CANONICAL_SPLITS.items()}


def get_rolling_splits(df: pd.DataFrame) -> list[dict]:
    out = []
    for sp in ROLLING_SPLITS:
        out.append(
            {
                "name": sp["name"],
                "train_dates": sp["train"],
                "test_dates": sp["test"],
                "train": slice_by_dates(df, *sp["train"]),
                "test": slice_by_dates(df, *sp["test"]),
            }
        )
    return out


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def classification_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray
) -> dict[str, float]:
    return {
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "positive_rate_true": float(np.mean(y_true)),
        "positive_rate_pred": float(np.mean(y_pred)),
    }


def paired_block_bootstrap(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_base: np.ndarray,
    n_boot: int = 1000,
    block_size: int = 30,
    seed: int = RANDOM_STATE,
) -> dict[str, dict[str, float]]:
    """Paired moving-block bootstrap 95% percentile CIs on regression metrics and baseline deltas."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    y_base = np.asarray(y_base, dtype=float)
    n = len(y_true)
    max_start = n - block_size
    n_blocks = int(np.ceil(n / block_size))
    rng = np.random.default_rng(seed)

    maes = np.empty(n_boot)
    rmses = np.empty(n_boot)
    r2s = np.empty(n_boot)
    d_rmse_abs = np.empty(n_boot)
    d_rmse_rel = np.empty(n_boot)
    d_mae_abs = np.empty(n_boot)
    d_r2 = np.empty(n_boot)

    for b in range(n_boot):
        starts = rng.integers(0, max_start + 1, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + block_size) for s in starts])[:n]
        yt = y_true[idx]
        yp = y_pred[idx]
        yb = y_base[idx]

        err_m = yt - yp
        err_b = yt - yb
        mae_m = np.mean(np.abs(err_m))
        mae_b = np.mean(np.abs(err_b))
        rmse_m = np.sqrt(np.mean(err_m ** 2))
        rmse_b = np.sqrt(np.mean(err_b ** 2))
        ss_tot = np.sum((yt - np.mean(yt)) ** 2)
        r2_m = 1.0 - np.sum(err_m ** 2) / ss_tot if ss_tot > 0 else 0.0
        r2_b = 1.0 - np.sum(err_b ** 2) / ss_tot if ss_tot > 0 else 0.0

        maes[b] = mae_m
        rmses[b] = rmse_m
        r2s[b] = r2_m
        d_rmse_abs[b] = rmse_m - rmse_b
        d_rmse_rel[b] = (rmse_m - rmse_b) / rmse_b * 100.0 if rmse_b > 0 else 0.0
        d_mae_abs[b] = mae_m - mae_b
        d_r2[b] = r2_m - r2_b

    def ci(arr: np.ndarray, point: float) -> dict[str, float]:
        lo, hi = np.percentile(arr, [2.5, 97.5])
        return {"point": float(point), "ci_low": float(lo), "ci_high": float(hi)}

    m_pt = regression_metrics(y_true, y_pred)
    b_pt = regression_metrics(y_true, y_base)
    return {
        "mae": ci(maes, m_pt["mae"]),
        "rmse": ci(rmses, m_pt["rmse"]),
        "r2": ci(r2s, m_pt["r2"]),
        "delta_rmse_vs_baseline": ci(d_rmse_abs, m_pt["rmse"] - b_pt["rmse"]),
        "delta_rmse_pct_vs_baseline": ci(
            d_rmse_rel, (m_pt["rmse"] - b_pt["rmse"]) / b_pt["rmse"] * 100.0
        ),
        "delta_mae_vs_baseline": ci(d_mae_abs, m_pt["mae"] - b_pt["mae"]),
        "delta_r2_vs_baseline": ci(d_r2, m_pt["r2"] - b_pt["r2"]),
    }


def multi_split_summary(values: list[float]) -> dict[str, float]:
    """Return mean, std, and Student-t 95% CI across splits."""
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    t_crit = float(stats.t.ppf(0.975, df=n - 1)) if n > 1 else 0.0
    half = t_crit * std / np.sqrt(n) if n > 1 else 0.0
    return {
        "mean": mean,
        "std": std,
        "ci_95_halfwidth": float(half),
        "ci_95_low": float(mean - half),
        "ci_95_high": float(mean + half),
        "per_split": [float(v) for v in arr],
    }


def build_regressor(arch: str, params: dict):
    if arch == "ridge":
        return Pipeline([("scaler", StandardScaler()), ("model", Ridge(**params))])
    if arch == "rf":
        return RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1, **params)
    if arch == "xgb":
        return XGBRegressor(
            random_state=RANDOM_STATE, n_jobs=-1, tree_method="hist", verbosity=0, **params
        )
    raise ValueError(f"Unknown regressor: {arch}")


def build_classifier(arch: str, params: dict, scale_pos_weight: float = 1.0):
    if arch == "logreg":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                        max_iter=1000,
                        **params,
                    ),
                ),
            ]
        )
    if arch == "rf":
        return RandomForestClassifier(
            class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1, **params
        )
    if arch == "xgb":
        return XGBClassifier(
            scale_pos_weight=scale_pos_weight,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            tree_method="hist",
            eval_metric="logloss",
            verbosity=0,
            **params,
        )
    raise ValueError(f"Unknown classifier: {arch}")
