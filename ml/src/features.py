import numpy as np
import pandas as pd

ENGINEERED_FEATURES = [
    "dist_m",
    "time_s",
    "notraffic_s",
    "querytime_min",
    "dayofweek",
    "mode",
    "time_sin",
    "time_cos",
    "is_rush_hour",
    "is_weekend",
    "historical_delay_ratio",
    "freeflow_speed_kmh",
]

NUMERIC_FEATURES = [
    "dist_m",
    "time_s",
    "notraffic_s",
    "querytime_min",
    "dayofweek",
    "time_sin",
    "time_cos",
    "is_rush_hour",
    "is_weekend",
    "historical_delay_ratio",
    "freeflow_speed_kmh",
]

CATEGORICAL_FEATURES = ["mode"]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add cyclical time, rush-hour, weekend, delay-ratio, and speed features."""
    out = df.copy()

    query_min = pd.to_numeric(out["querytime_min"], errors="coerce").fillna(720.0)
    dayofweek = pd.to_numeric(out["dayofweek"], errors="coerce").fillna(0).astype(int)
    dist_m = pd.to_numeric(out["dist_m"], errors="coerce").clip(lower=1.0)
    time_s = pd.to_numeric(out["time_s"], errors="coerce").clip(lower=1.0)
    notraffic_s = pd.to_numeric(out["notraffic_s"], errors="coerce").clip(lower=1.0)

    angle = 2.0 * np.pi * (query_min % 1440.0) / 1440.0
    out["time_sin"] = np.sin(angle)
    out["time_cos"] = np.cos(angle)

    # Morning peak: 07:30-10:30 (450-630), Evening peak: 17:00-20:30 (1020-1230)
    out["is_rush_hour"] = (
        ((query_min >= 450) & (query_min <= 630))
        | ((query_min >= 1020) & (query_min <= 1230))
    ).astype(int)

    out["is_weekend"] = dayofweek.isin([5, 6]).astype(int)
    out["historical_delay_ratio"] = (time_s / notraffic_s).clip(0.5, 5.0)
    out["freeflow_speed_kmh"] = ((dist_m / 1000.0) / (notraffic_s / 3600.0)).clip(1.0, 150.0)

    return out


def label_congestion(delay_ratio: pd.Series) -> pd.Series:
    """Discretize traffic_s / notraffic_s into Low, Medium, and High congestion."""
    conditions = [
        delay_ratio <= 1.05,
        (delay_ratio > 1.05) & (delay_ratio <= 1.15),
        delay_ratio > 1.15,
    ]
    choices = ["Low", "Medium", "High"]
    return pd.Series(
        np.select(conditions, choices, default="Medium"),
        index=delay_ratio.index,
    )
