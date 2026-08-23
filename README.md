# PJME Electricity Demand Forecasting

Forecasting hourly electricity demand for the PJME zone (PJM Interconnection),
comparing **classical statistical time-series models** against
**feature-based machine learning models** under a realistic, leakage-free,
time-based evaluation protocol — then deploying the winner as an interactive
Streamlit app.

> **Central question:** How well can classical statistical time-series models
> and feature-based ML models forecast electricity demand, and which
> approach performs best under realistic temporal validation?

## Results at a glance

On the held-out test set (final 12 months, never touched during model
selection), the deployed model reaches:

| Metric | Value |
|---|---|
| MAE  | ~1,390 MW |
| RMSE | ~2,120 MW |
| MAPE | ~4.07% |

(Exact numbers are written to `models/deployment_meta.json` when you rerun
notebook 05 — this project trains on your own run of the data, so treat the
numbers above as indicative of what to expect.)

Full walk-forward comparison across **10 models** (6 statistical + 4 ML) is
in `models/final_leaderboard.csv` and rendered in the Streamlit app's
**Model Comparison** tab.

## Project structure

```
pjme-forecasting/
├── app
    └── app.py  #Streamlit
├── data/
│   └── PJME_hourly.csv          # raw input (Datetime, PJME_MW)
├── notebooks/
│   ├── 01_data_understanding.ipynb    # EDA, stationarity, ACF/PACF, decomposition
│   ├── 02_data_preparation.ipynb      # cleaning, features, train/val/test + walk-forward splits
│   ├── 03_statistical_models.ipynb    # Naive, Seasonal Naive, ETS, AR, ARIMA, SARIMA
│   ├── 04_ml_models.ipynb             # Linear Regression, Random Forest, XGBoost, LightGBM
│   └── 05_model_comparison.ipynb      # leaderboard, error analysis, final model export
├── models/                       # generated: metrics, trained model, deployment artifacts
├── src/           #Reproducible app structure
│   └── features.py 
    └── predict.py
    └── preprocessing.py
    └── train.py 
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── DEPLOYMENT.md
└── README.md
```

## Methodology

### 1. Data understanding (`01`)
- Reindex to a full hourly grid, interpolate small gaps (mostly DST clock
  changes), check for duplicate timestamps.
- Visualize at multiple scales (full history, a month, two weeks) to read
  off daily/weekly seasonality.
- STL decomposition, ADF/KPSS stationarity tests, ACF/PACF out to 200 lags
  to see both the daily (24h) and weekly (168h) seasonal spikes.

### 2. Data preparation (`02`)
- **Time-based split**: train / 12-month validation / 12-month test, no
  shuffling, ever.
- **Walk-forward validation**: expanding-window folds inside the validation
  period, each forecasting 24h ahead — this is what all models in `03` and
  `04` are actually scored on, simulating periodic retraining in production.
- **Feature engineering** for the ML family: `lag_1/24/48/168`,
  `rolling_mean/std_24`, `rolling_mean_168`, calendar features (hour,
  day-of-week, month, is_weekend) plus cyclical sin/cos encodings. All
  lag/rolling features are shifted so no row ever sees information from the
  time it's trying to predict (verified in the notebook).

### 3. Modeling — two families, compared head-to-head

**Family A — statistical time-series** (`03`): Naive → Seasonal Naive →
Exponential Smoothing (Holt-Winters) → AR → ARIMA → SARIMA (`s=24`, daily
seasonality). MA/ARMA are studied for what they teach about the ARIMA
family but not pushed as final competing models, since a purely
non-seasonal MA/ARMA model isn't competitive on a series this seasonal —
that's an expected, documented result, not a bug.

**Family B — feature-based ML** (`04`): Linear Regression → Random Forest →
XGBoost → LightGBM, trained on the lag/rolling/calendar feature set, forecast
recursively for `lag_1` (the only feature not knowable ahead of time) while
`lag_24/48/168` and calendar features are computed directly from real
history at every step.

### 4. Evaluation & selection (`05`)
- Combines both leaderboards, picks a champion balancing accuracy against
  deployment practicality (fast retraining/serving matters for a live app).
- Refits the champion once on train+validation and scores it **once** on
  the untouched test set — the project's single headline number.
- Error analysis: MAE by hour of day, day of week, month, and by demand
  level (peak vs. typical vs. low) — useful for anyone consuming the
  forecast operationally.
- Persists `models/final_model.joblib`, `models/full_feature_history.parquet`,
  and `models/deployment_meta.json` for the Streamlit app.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate      # optional but recommended
pip install -r requirements.txt

# 1. Run the notebooks in order (top to bottom, in Vscode or Colab or Jupyter)
jupyter notebook notebooks/01_data_understanding.ipynb
# ... 02, 03, 04, 05 ...

# 2. Launch the app once notebook 05 has written models/*
streamlit run app/app.py
```

Or non-interactively:

```bash
pip install -r requirements.txt
for nb in notebooks/0*.ipynb; do
  jupyter nbconvert --to notebook --execute --inplace "$nb"
done
streamlit run app/app.py
```

## Data

[PJM Dataset](https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption/) hourly energy consumption for
the PJME zone, `Datetime, PJME_MW`, ~145K hourly rows from Dec 2002 to Jan
2018.

## Notes & limitations

- SARIMA uses `s=24` (daily seasonality) rather than `s=168` (weekly):
  classical SARIMA state-space cost grows with the seasonal period, making
  `s=168` impractical to refit at every walk-forward fold. Weekly structure
  is instead captured via `lag_168` in the ML feature set and via SARIMA's
  seasonal AR/MA terms layered on the daily cycle. This trade-off is
  documented in notebook 03.
- The recursive multi-step forecast for ML models only recurses on `lag_1`;
  all other lag/rolling/calendar features are computed from real history at
  every step, which limits (but doesn't eliminate) compounding error over
  longer horizons and see the error-analysis section of notebook 05 before
  trusting forecasts much beyond ~48–72h.
- This is a portfolio/learning project, not a production forecasting
  system as there are no monitoring, drift detection or automated retraining pipeline
  is included.
