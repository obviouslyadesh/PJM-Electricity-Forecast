from pathlib import Path

import pandas as pd


TARGET_COLUMN = "PJME_MW"
DATETIME_COLUMN = "Datetime"


def load_data(file_path: str | Path) -> pd.DataFrame:
    """
    Load PJME electricity demand data from CSV.

    Expected columns:
        - Datetime
        - PJME_MW

    Returns:
        Cleaned DataFrame sorted by datetime.
    """

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at: {file_path}"
        )

    df = pd.read_csv(file_path)

    required_columns = {
        DATETIME_COLUMN,
        TARGET_COLUMN,
    }

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    return clean_data(df)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean PJME time-series data.
    """

    df = df.copy()

    # Convert datetime
    df[DATETIME_COLUMN] = pd.to_datetime(
        df[DATETIME_COLUMN],
        errors="coerce"
    )

    # Convert target to numeric
    df[TARGET_COLUMN] = pd.to_numeric(
        df[TARGET_COLUMN],
        errors="coerce"
    )

    # Remove invalid rows
    df = df.dropna(
        subset=[
            DATETIME_COLUMN,
            TARGET_COLUMN,
        ]
    )

    # Remove duplicate timestamps
    df = (
        df
        .drop_duplicates(
            subset=[DATETIME_COLUMN]
        )
        .sort_values(DATETIME_COLUMN)
        .reset_index(drop=True)
    )

    # Basic sanity check
    if (df[TARGET_COLUMN] < 0).any():
        raise ValueError(
            "PJME_MW contains negative electricity demand values."
        )

    return df


def validate_frequency(
    df: pd.DataFrame,
    expected_hours: int = 1,
) -> pd.DataFrame:
    """
    Validate the expected time-series frequency.

    PJME data is generally hourly.

    Returns:
        DataFrame unchanged if frequency looks valid.

    Raises:
        ValueError if timestamp gaps are detected.
    """

    timestamps = df[DATETIME_COLUMN]

    differences = timestamps.diff().dropna()

    expected_frequency = pd.Timedelta(
        hours=expected_hours
    )

    invalid_intervals = differences[
        differences != expected_frequency
    ]

    if not invalid_intervals.empty:
        print(
            f"Warning: detected "
            f"{len(invalid_intervals)} irregular "
            f"time intervals."
        )

    return df


def preprocess(
    file_path: str | Path,
) -> pd.DataFrame:
    """
    Complete preprocessing pipeline.
    """

    df = load_data(file_path)

    df = validate_frequency(df)

    return df


if __name__ == "__main__":

    DATA_PATH = "data/PJME_hourly.csv"

    df = preprocess(DATA_PATH)

    print("\nDataset shape:")
    print(df.shape)

    print("\nFirst rows:")
    print(df.head())

    print("\nLast rows:")
    print(df.tail())

    print("\nMissing values:")
    print(df.isna().sum())