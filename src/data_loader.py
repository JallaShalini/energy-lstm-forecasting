import pandas as pd
from pathlib import Path


def load_and_process_raw_data():
    """
    Loads the UCI household power consumption dataset,
    cleans it, resamples to hourly energy consumption,
    and saves the processed file.
    """

    # -----------------------------------
    # Resolve project root dynamically
    # -----------------------------------
    PROJECT_ROOT = Path(__file__).resolve().parent.parent

    raw_data_path = PROJECT_ROOT / "data" / "raw" / "household_power_consumption.txt"
    processed_data_path = PROJECT_ROOT / "data" / "processed" / "energy_hourly.csv"

    # Ensure processed directory exists
    processed_data_path.parent.mkdir(parents=True, exist_ok=True)

    print("Loading raw dataset...")
    print(f"Reading from: {raw_data_path}")

    # -----------------------------------
    # Load dataset
    # -----------------------------------
    df = pd.read_csv(
        raw_data_path,
        sep=";",
        na_values="?",
        low_memory=False
    )

    # -----------------------------------
    # Create datetime column
    # -----------------------------------
    df["datetime"] = pd.to_datetime(
        df["Date"] + " " + df["Time"],
        format="%d/%m/%Y %H:%M:%S",
        errors="coerce"
    )

    df.drop(columns=["Date", "Time"], inplace=True)
    df.set_index("datetime", inplace=True)

    print(f"Initial shape: {df.shape}")

    # -----------------------------------
    # Convert energy to numeric
    # -----------------------------------
    df["Global_active_power"] = pd.to_numeric(
        df["Global_active_power"], errors="coerce"
    )

    # -----------------------------------
    # Handle missing values
    # -----------------------------------
    missing_before = df["Global_active_power"].isna().sum()
    print(f"Missing values before cleaning: {missing_before}")

    df["Global_active_power"].fillna(method="ffill", inplace=True)

    missing_after = df["Global_active_power"].isna().sum()
    print(f"Missing values after cleaning: {missing_after}")

    # -----------------------------------
    # Resample to hourly consumption
    # -----------------------------------
    print("Resampling to hourly frequency...")

    hourly_df = (
        df["Global_active_power"]
        .resample("H")
        .mean()
        .to_frame(name="energy_consumption")
    )

    print(f"Hourly data shape: {hourly_df.shape}")

    # -----------------------------------
    # Save processed data
    # -----------------------------------
    hourly_df.to_csv(processed_data_path)

    print("Processed data saved successfully")
    print(f"Saved to: {processed_data_path}")


if __name__ == "__main__":
    load_and_process_raw_data()

