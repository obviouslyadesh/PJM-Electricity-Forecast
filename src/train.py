# src/train.py

from pathlib import Path
import json

import joblib
import mlflow
import mlflow.xgboost
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
)

from xgboost import XGBRegressor

from preprocessing import (
    preprocess,
    TARGET_COLUMN,
)

from features import (
    create_features,
    FEATURE_COLUMNS,
)


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

DATA_PATH = Path(
    "data/PJME_hourly.csv"
)

MODEL_DIR = Path(
    "models"
)

MODEL_PATH = (
    MODEL_DIR /
    "pjme_model.joblib"
)

FEATURE_PATH = (
    MODEL_DIR /
    "feature_columns.json"
)

MLFLOW_EXPERIMENT = (
    "PJME-Electricity-Forecasting"
)


# ---------------------------------------------------------
# Model Configuration
# ---------------------------------------------------------

MODEL_PARAMS = {
    "n_estimators": 500,
    "learning_rate": 0.05,
    "max_depth": 8,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "objective": "reg:squarederror",
    "random_state": 42,
}


# ---------------------------------------------------------
# Metrics
# ---------------------------------------------------------

def calculate_mape(
    y_true,
    y_pred,
) -> float:

    denominator = y_true.abs()

    mask = denominator != 0

    return (
        (
            (
                y_true[mask] -
                y_pred[mask]
            ).abs()
            /
            denominator[mask]
        ).mean()
        * 100
    )


# ---------------------------------------------------------
# Training
# ---------------------------------------------------------

def train():

    print("=" * 60)
    print("PJME Forecasting Training Pipeline")
    print("=" * 60)

    # Create model directory
    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # -----------------------------------------------------
    # Load + preprocess
    # -----------------------------------------------------

    print("\n[1/6] Loading data...")

    df = preprocess(
        DATA_PATH
    )

    print(
        f"Loaded {len(df):,} observations."
    )

    # -----------------------------------------------------
    # Feature engineering
    # -----------------------------------------------------

    print("\n[2/6] Creating features...")

    df = create_features(df)

    print(
        f"Feature dataset shape: {df.shape}"
    )

    # -----------------------------------------------------
    # Train/test split
    # -----------------------------------------------------

    print("\n[3/6] Splitting data...")

    # IMPORTANT:
    # Do NOT randomly shuffle time-series data.

    split_index = int(
        len(df) * 0.8
    )

    train_df = df.iloc[
        :split_index
    ]

    test_df = df.iloc[
        split_index:
    ]

    X_train = train_df[
        FEATURE_COLUMNS
    ]

    y_train = train_df[
        TARGET_COLUMN
    ]

    X_test = test_df[
        FEATURE_COLUMNS
    ]

    y_test = test_df[
        TARGET_COLUMN
    ]

    print(
        f"Training observations: "
        f"{len(X_train):,}"
    )

    print(
        f"Testing observations: "
        f"{len(X_test):,}"
    )

    # -----------------------------------------------------
    # MLflow
    # -----------------------------------------------------

    print("\n[4/6] Starting MLflow...")

    mlflow.set_experiment(
        MLFLOW_EXPERIMENT
    )

    with mlflow.start_run():

        # -------------------------------------------------
        # Train model
        # -------------------------------------------------

        print("\nTraining XGBoost...")

        model = XGBRegressor(
            **MODEL_PARAMS
        )

        model.fit(
            X_train,
            y_train,
        )

        # -------------------------------------------------
        # Predictions
        # -------------------------------------------------

        y_pred = model.predict(
            X_test
        )

        # -------------------------------------------------
        # Metrics
        # -------------------------------------------------

        mae = mean_absolute_error(
            y_test,
            y_pred,
        )

        rmse = mean_squared_error(
            y_test,
            y_pred,
        ) ** 0.5

        mape = calculate_mape(
            y_test,
            pd.Series(
                y_pred,
                index=y_test.index,
            ),
        )

        print("\nModel Performance")
        print("-" * 40)
        print(f"MAE  : {mae:,.2f} MW")
        print(f"RMSE : {rmse:,.2f} MW")
        print(f"MAPE : {mape:.2f}%")

        # -------------------------------------------------
        # Log MLflow
        # -------------------------------------------------

        mlflow.log_params(
            MODEL_PARAMS
        )

        mlflow.log_metrics({
            "mae": mae,
            "rmse": rmse,
            "mape": mape,
        })

        mlflow.log_param(
            "feature_count",
            len(FEATURE_COLUMNS),
        )

        mlflow.log_param(
            "train_samples",
            len(X_train),
        )

        mlflow.log_param(
            "test_samples",
            len(X_test),
        )

        # -------------------------------------------------
        # Save model
        # -------------------------------------------------

        print("\n[5/6] Saving model...")

        joblib.dump(
            model,
            MODEL_PATH,
        )

        # Save feature list
        with open(
            FEATURE_PATH,
            "w",
        ) as f:

            json.dump(
                FEATURE_COLUMNS,
                f,
                indent=4,
            )

        # Log model to MLflow
        mlflow.xgboost.log_model(
            model,
            name="pjme_model",
        )

        print(
            f"Model saved to: {MODEL_PATH}"
        )

        # -------------------------------------------------
        # Finish
        # -------------------------------------------------

        print("\n[6/6] Training complete.")

        print(
            f"MLflow Run ID: "
            f"{mlflow.active_run().info.run_id}"
        )


if __name__ == "__main__":
    train()