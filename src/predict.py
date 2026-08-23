# src/predict.py

from pathlib import Path

import joblib
import pandas as pd

from preprocessing import (
    preprocess,
    DATETIME_COLUMN,
    TARGET_COLUMN,
)

from features import (
    create_features,
    FEATURE_COLUMNS,
)


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

MODEL_PATH = Path(
    "models/pjme_model.joblib"
)

DATA_PATH = Path(
    "data/PJME_hourly.csv"
)


# ---------------------------------------------------------
# Load Model
# ---------------------------------------------------------

def load_model():

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"Model not found at "
            f"{MODEL_PATH}. "
            f"Run train.py first."
        )

    return joblib.load(
        MODEL_PATH
    )


# ---------------------------------------------------------
# Generate Forecast
# ---------------------------------------------------------

def generate_predictions(
    data_path: str | Path = DATA_PATH,
) -> pd.DataFrame:
    """
    Generate predictions using the trained model.

    Returns:
        DataFrame containing:
        Datetime
        Actual demand
        Predicted demand
    """

    model = load_model()

    # Load and preprocess
    df = preprocess(
        data_path
    )

    # Feature engineering
    df_features = create_features(
        df
    )

    # Create prediction
    predictions = model.predict(
        df_features[
            FEATURE_COLUMNS
        ]
    )

    result = pd.DataFrame({

        DATETIME_COLUMN:
            df_features[
                DATETIME_COLUMN
            ],

        TARGET_COLUMN:
            df_features[
                TARGET_COLUMN
            ],

        "Predicted_MW":
            predictions,
    })

    return result


# ---------------------------------------------------------
# Latest Forecast
# ---------------------------------------------------------

def get_latest_forecast(
    data_path: str | Path = DATA_PATH,
) -> dict:
    """
    Return the latest prediction.
    """

    predictions = generate_predictions(
        data_path
    )

    latest = predictions.iloc[-1]

    return {
        "datetime": str(
            latest[DATETIME_COLUMN]
        ),

        "actual_mw": float(
            latest[TARGET_COLUMN]
        ),

        "predicted_mw": float(
            latest["Predicted_MW"]
        ),
    }


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

if __name__ == "__main__":

    predictions = generate_predictions()

    print("\nLatest predictions:")
    print(
        predictions.tail(10)
        .to_string(index=False)
    )

    print("\nLatest forecast:")

    print(
        get_latest_forecast()
    )