import pandas as pd
from pathlib import Path


def create_features():
    print("Starting feature engineering...")

    # ------------------------------------------------
    # Define project paths
    # ------------------------------------------------
    project_root = Path(__file__).resolve().parents[1]

    input_path = project_root / "data" / "processed" / "energy_hourly_scaled.csv"
    holidays_path = project_root / "data" / "external" / "holidays_in.csv"
    output_path = project_root / "data" / "processed" / "energy_features.csv"

    # ------------------------------------------------
    # Load scaled energy data
    # ------------------------------------------------
    print(f"Loading data from: {input_path}")
    df = pd.read_csv(input_path, parse_dates=["datetime"])
    df.set_index("datetime", inplace=True)

    print(f"Initial shape: {df.shape}")

    # ------------------------------------------------
    # Timestamp-based features
    # ------------------------------------------------
    df["hour"] = df.index.hour
    df["day_of_week"] = df.index.dayofweek
    df["month"] = df.index.month

    # Weekend flag (Saturday=5, Sunday=6)
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)

    print("Timestamp features created")

    # ------------------------------------------------
    # Holiday feature
    # ------------------------------------------------
    print(f"Loading holidays from: {holidays_path}")
    holidays = pd.read_csv(holidays_path, parse_dates=["date"])
    holiday_dates = holidays["date"].dt.date

    df["is_holiday"] = (
    pd.Series(df.index.date, index=df.index)
    .isin(holiday_dates)
    .astype(int)
    )

    print("Holiday feature created")

    # ------------------------------------------------
    # Lag features (recommended)
    # ------------------------------------------------
    df["lag_1"] = df["energy_consumption"].shift(1)
    df["lag_24"] = df["energy_consumption"].shift(24)

    print("Lag features created (t-1, t-24)")

    # ------------------------------------------------
    # Handle NaNs created by lagging
    # ------------------------------------------------
    missing_before = df.isna().sum().sum()
    print(f"Missing values before drop: {missing_before}")

    df.dropna(inplace=True)

    missing_after = df.isna().sum().sum()
    print(f"Missing values after drop: {missing_after}")

    # ------------------------------------------------
    # Save engineered dataset
    # ------------------------------------------------
    df.to_csv(output_path)
    print(f"Feature-engineered data saved to: {output_path}")
    print(f"Final shape: {df.shape}")

    print("Feature engineering completed successfully.")


if __name__ == "__main__":
    create_features()
