import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

APP_DIR = Path(__file__).parent
MODELS_DIR = APP_DIR.parent / "models"

st.set_page_config(page_title="PJME Electricity Demand Forecast", page_icon="⚡", layout="wide")


# --------------------------------------------------------------------------
# Cached loaders
# --------------------------------------------------------------------------
@st.cache_resource
def load_model():
    return joblib.load(MODELS_DIR / "final_model.joblib")


@st.cache_resource
def load_meta():
    with open(MODELS_DIR / "deployment_meta.json") as f:
        return json.load(f)


@st.cache_data
def load_feature_history():
    df = pd.read_parquet(MODELS_DIR / "full_feature_history.parquet")
    df.index = pd.DatetimeIndex(df.index, freq="h")
    return df


@st.cache_data
def load_leaderboard():
    return pd.read_csv(MODELS_DIR / "final_leaderboard.csv")


# --------------------------------------------------------------------------
# Forecasting logic (mirrors notebooks/05_model_comparison.ipynb)
# --------------------------------------------------------------------------
def build_future_features(history: pd.DataFrame, start_ts: pd.Timestamp, horizon: int,
                           feature_cols: list, target_col: str) -> pd.DataFrame:
    """Build a feature frame for `horizon` future hourly timestamps starting
    at `start_ts`, using calendar features (always known) and lag/rolling
    features computed from `history` (only known for lags >= 24, since the
    model itself fills lag_1 recursively at prediction time)."""
    future_index = pd.date_range(start_ts, periods=horizon, freq="h")
    rows = []
    for ts in future_index:
        row = {}
        row["hour"] = ts.hour
        row["day_of_week"] = ts.dayofweek
        row["month"] = ts.month
        row["is_weekend"] = int(ts.dayofweek >= 5)
        row["hour_sin"] = np.sin(2 * np.pi * ts.hour / 24)
        row["hour_cos"] = np.cos(2 * np.pi * ts.hour / 24)
        row["dow_sin"] = np.sin(2 * np.pi * ts.dayofweek / 7)
        row["dow_cos"] = np.cos(2 * np.pi * ts.dayofweek / 7)

        for lag in [24, 48, 168]:
            lag_ts = ts - pd.Timedelta(hours=lag)
            row[f"lag_{lag}"] = history[target_col].get(lag_ts, np.nan)

        window_end = ts - pd.Timedelta(hours=1)
        window_24 = history[target_col].loc[window_end - pd.Timedelta(hours=23):window_end]
        window_168 = history[target_col].loc[window_end - pd.Timedelta(hours=167):window_end]
        row["rolling_mean_24"] = window_24.mean()
        row["rolling_std_24"] = window_24.std()
        row["rolling_mean_168"] = window_168.mean()

        rows.append(row)

    return pd.DataFrame(rows, index=future_index)


def forecast(model, history: pd.DataFrame, start_ts: pd.Timestamp, horizon: int,
             feature_cols: list, target_col: str) -> pd.Series:
    future_feats = build_future_features(history, start_ts, horizon, feature_cols, target_col)
    running_history = history[target_col].copy()

    preds = []
    for ts in future_feats.index:
        row = future_feats.loc[[ts]].copy()
        lag1_ts = ts - pd.Timedelta(hours=1)
        row["lag_1"] = running_history.get(lag1_ts, np.nan)

        # If any feature is still missing (e.g. asked to forecast further back
        # than 168h of history exists), fall back to the last known value.
        row = row[feature_cols]
        if row.isna().any(axis=None):
            row = row.fillna(running_history.iloc[-1])

        pred = float(model.predict(row)[0])
        preds.append(pred)
        running_history.loc[ts] = pred

    return pd.Series(preds, index=future_feats.index, name="forecast")


# --------------------------------------------------------------------------
# UI
# --------------------------------------------------------------------------
st.title("⚡ PJME Electricity Demand Forecast")
st.caption(
    "Champion model selected via walk-forward validation across classical "
    "time-series models (Naive, ETS, AR, ARIMA, SARIMA) and feature-based "
    "ML models (Linear Regression, Random Forest, XGBoost, LightGBM). "
    "See the *Model Comparison* tab for the full evaluation."
)

try:
    model = load_model()
    meta = load_meta()
    history = load_feature_history()
except FileNotFoundError:
    st.error(
        "Model artifacts not found in `models/`. Run notebooks 01–05 first "
        "(they save `final_model.joblib`, `deployment_meta.json`, and "
        "`full_feature_history.parquet` into that folder)."
    )
    st.stop()

tab_forecast, tab_compare, tab_about = st.tabs(["📈 Forecast", "🏆 Model Comparison", "ℹ️ About"])

with tab_forecast:
    col1, col2 = st.columns([1, 1])
    last_ts = history.index.max()
    min_start = last_ts - pd.Timedelta(hours=len(history) - 200)  # need some history buffer
    default_start = last_ts - pd.Timedelta(hours=24 * 7)

    with col1:
        start_date = st.date_input(
            "Forecast start date",
            value=default_start.date(),
            min_value=(history.index.min() + pd.Timedelta(days=8)).date(),
            max_value=last_ts.date(),
        )
        start_hour = st.slider("Forecast start hour", 0, 23, int(default_start.hour))
    with col2:
        horizon = st.selectbox("Horizon", options=[24], index=0,
                                format_func=lambda h: f"{h} hours ({h // 24} day{'s' if h > 24 else ''})")

    start_ts = pd.Timestamp(start_date) + pd.Timedelta(hours=start_hour)

    if st.button("Generate Forecast", type="primary"):
        with st.spinner("Forecasting..."):
            preds = forecast(model, history, start_ts, horizon,
                              meta["feature_cols"], meta["target_col"])

            # If actuals exist for this window (historical backtest), show them too
            actuals = history[meta["target_col"]].reindex(preds.index)

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=preds.index, y=preds.values, name="Forecast",
                                  line=dict(color="#E45756", width=2)))
        if actuals.notna().any():
            fig.add_trace(go.Scatter(x=actuals.index, y=actuals.values, name="Actual",
                                      line=dict(color="#4C78A8", width=2)))
        fig.update_layout(
            title=f"Forecasted electricity demand — {horizon}h from {start_ts}",
            xaxis_title="Time", yaxis_title="MW", hovermode="x unified",
            height=450, margin=dict(t=60),
        )
        st.plotly_chart(fig, use_container_width=True)

        m1, m2, m3 = st.columns(3)
        m1.metric("Model", meta["champion_model"])
        m2.metric("Test MAE (offline)", f'{meta["test_mae"]:,.0f} MW')
        m3.metric("Test MAPE (offline)", f'{meta["test_mape"]:.2f}%')

        if actuals.notna().any() and actuals.notna().sum() == len(preds):
            mae = float(np.mean(np.abs(preds.values - actuals.values)))
            mape = float(np.mean(np.abs((actuals.values - preds.values) / actuals.values)) * 100)
            st.info(f"Backtest on this window: MAE = {mae:,.0f} MW, MAPE = {mape:.2f}%")

        st.download_button(
            "Download forecast as CSV",
            data=preds.rename("forecast_MW").to_csv().encode("utf-8"),
            file_name=f"pjme_forecast_{start_ts:%Y%m%d_%H}.csv",
            mime="text/csv",
        )

with tab_compare:
    st.subheader("Offline model comparison (walk-forward validation)")
    leaderboard = load_leaderboard()
    st.dataframe(leaderboard, use_container_width=True, hide_index=True)

    fig = go.Figure(go.Bar(
        x=leaderboard["MAE"], y=leaderboard["model"], orientation="h",
        marker_color=leaderboard["family"].map({"Statistical": "#4C72B0", "ML": "#DD8452"}),
    ))
    fig.update_layout(title="Average walk-forward MAE by model (lower is better)",
                       xaxis_title="MAE (MW)", height=420, yaxis=dict(autorange="reversed"))
    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "Full methodology — walk-forward folds, stationarity tests, ACF/PACF, "
        "feature importance, and error analysis by hour/day/month — is in "
        "`notebooks/01` through `notebooks/05`."
    )

with tab_about:
    st.markdown(f"""
    ### About this app

    This dashboard serves the champion model produced by the notebooks in
    `notebooks/`, which compare **classical statistical time-series models**
    (Naive, Seasonal Naive, Exponential Smoothing, AR, ARIMA, SARIMA)
    against **feature-based machine learning models** (Linear Regression,
    Random Forest, XGBoost, LightGBM) using **time-based train/validation/test
    splits and expanding-window walk-forward validation** — never a random
    shuffle, to avoid leaking future information into the past.

    - **Deployed model:** `{meta['champion_model']}`
    - **Trained through:** `{meta['trained_through']}`
    - **Offline test MAE:** {meta['test_mae']:,.0f} MW
    - **Offline test RMSE:** {meta['test_rmse']:,.0f} MW
    - **Offline test MAPE:** {meta['test_mape']:.2f}%

    Data: [PJM Interconnection hourly energy consumption](https://www.pjm.com/),
    PJME zone, hourly MW from {history.index.min():%Y-%m-%d} to {history.index.max():%Y-%m-%d}.
    """)
