import pandas as pd
from pathlib import Path
from sklearn.preprocessing import MinMaxScaler
import pickle


def preprocess_and_scale():
    print("Starting preprocessing step...")

    # -----------------------------
    # Define paths
    # -----------------------------
    project_root = Path(__file__).resolve().parents[1]

    input_path = project_root / "data" / "processed" / "energy_hourly.csv"
    output_path = project_root / "data" / "processed" / "energy_hourly_scaled.csv"
    scaler_path = project_root / "models" / "scaler.pkl"

    # -----------------------------
    # Load data
    # -----------------------------
    print(f"Loading data from: {input_path}")
    df = pd.read_csv(input_path, parse_dates=["datetime"])
    df.set_index("datetime", inplace=True)

    print(f"Initial shape: {df.shape}")

    # -----------------------------
    # Handle missing values
    # -----------------------------
    missing_before = df.isna().sum().sum()
    print(f"Missing values before fill: {missing_before}")

    df["energy_consumption"] = df["energy_consumption"].ffill()

    missing_after = df.isna().sum().sum()
    print(f"Missing values after fill: {missing_after}")

    # -----------------------------
    # Scaling (0–1)
    # -----------------------------
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_values = scaler.fit_transform(df[["energy_consumption"]])

    df_scaled = pd.DataFrame(
        scaled_values,
        index=df.index,
        columns=["energy_consumption"]
    )

    # -----------------------------
    # Save scaled data
    # -----------------------------
    df_scaled.to_csv(output_path)
    print(f"Scaled data saved to: {output_path}")

    # -----------------------------
    # Save scaler
    # -----------------------------
    with open(scaler_path, "wb") as f:
        pickle.dump(scaler, f)

    print(f"Scaler saved to: {scaler_path}")
    print("Preprocessing completed successfully.")


if __name__ == "__main__":
    preprocess_and_scale()
