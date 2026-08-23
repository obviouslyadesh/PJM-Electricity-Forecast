import pandas as pd
import numpy as np

from preprocessing import (
    DATETIME_COLUMN,
    TARGET_COLUMN,
)


# ---------------------------------------------------------
# Calendar Features
# ---------------------------------------------------------

def create_calendar_features(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Create time-based calendar features.
    """

    df = df.copy()

    dt = df[DATETIME_COLUMN]

    df["hour"] = dt.dt.hour

    df["day_of_week"] = dt.dt.dayofweek

    df["day_of_month"] = dt.dt.day

    df["month"] = dt.dt.month

    df["week_of_year"] = dt.dt.isocalendar().week.astype(int)

    df["is_weekend"] = (
        df["day_of_week"] >= 5
    ).astype(int)

    return df


# ---------------------------------------------------------
# Cyclical Features
# ---------------------------------------------------------

def create_cyclical_features(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Encode cyclical time features using sine/cosine.
    """

    df = df.copy()

    df["hour_sin"] = np.sin(
        2 * np.pi * df["hour"] / 24
    )

    df["hour_cos"] = np.cos(
        2 * np.pi * df["hour"] / 24
    )

    df["dow_sin"] = np.sin(
        2 * np.pi * df["day_of_week"] / 7
    )

    df["dow_cos"] = np.cos(
        2 * np.pi * df["day_of_week"] / 7
    )

    df["month_sin"] = np.sin(
        2 * np.pi * df["month"] / 12
    )

    df["month_cos"] = np.cos(
        2 * np.pi * df["month"] / 12
    )

    return df


# ---------------------------------------------------------
# Lag Features
# ---------------------------------------------------------

def create_lag_features(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Create historical demand lag features.
    """

    df = df.copy()

    lag_periods = [
        1,
        24,
        48,
        168,
    ]

    for lag in lag_periods:

        df[f"lag_{lag}"] = (
            df[TARGET_COLUMN]
            .shift(lag)
        )

    return df


# ---------------------------------------------------------
# Rolling Features
# ---------------------------------------------------------

def create_rolling_features(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Create rolling statistics using historical demand.

    shift(1) is intentionally used so that the current
    target value is never included in its own features.
    """

    df = df.copy()

    historical_demand = (
        df[TARGET_COLUMN]
        .shift(1)
    )

    df["rolling_mean_24"] = (
        historical_demand
        .rolling(window=24)
        .mean()
    )

    df["rolling_std_24"] = (
        historical_demand
        .rolling(window=24)
        .std()
    )

    df["rolling_mean_168"] = (
        historical_demand
        .rolling(window=168)
        .mean()
    )

    df["rolling_std_168"] = (
        historical_demand
        .rolling(window=168)
        .std()
    )

    return df


# ---------------------------------------------------------
# Complete Feature Pipeline
# ---------------------------------------------------------

def create_features(
    df: pd.DataFrame,
    drop_na: bool = True,
) -> pd.DataFrame:
    """
    Complete feature engineering pipeline.
    """

    df = df.copy()

    df = create_calendar_features(df)

    df = create_cyclical_features(df)

    df = create_lag_features(df)

    df = create_rolling_features(df)

    if drop_na:
        df = df.dropna().reset_index(drop=True)

    return df


# ---------------------------------------------------------
# Feature List
# ---------------------------------------------------------

FEATURE_COLUMNS = [
    "hour",
    "day_of_week",
    "day_of_month",
    "month",
    "week_of_year",
    "is_weekend",

    "hour_sin",
    "hour_cos",

    "dow_sin",
    "dow_cos",

    "month_sin",
    "month_cos",

    "lag_1",
    "lag_24",
    "lag_48",
    "lag_168",

    "rolling_mean_24",
    "rolling_std_24",

    "rolling_mean_168",
    "rolling_std_168",
]