import numpy as np
import pandas as pd
from pathlib import Path


def create_sliding_windows(data, input_window=72, output_window=24):
    """
    Creates sequence-to-sequence sliding windows.
    X shape: (samples, 72, features)
    y shape: (samples, 24)
    """
    X, y = [], []

    for i in range(len(data) - input_window - output_window + 1):
        X.append(data[i : i + input_window, :])
        y.append(data[i + input_window : i + input_window + output_window, 0])

    return np.array(X), np.array(y)


def generate_train_val_test():
    print("Starting sliding window generation...")

    # ------------------------------------------------
    # Paths
    # ------------------------------------------------
    project_root = Path(__file__).resolve().parents[1]

    input_path = project_root / "data" / "processed" / "energy_features.csv"
    output_dir = project_root / "data" / "processed"

    # ------------------------------------------------
    # Load feature-engineered data
    # ------------------------------------------------
    print(f"Loading data from: {input_path}")
    df = pd.read_csv(input_path)

    values = df.drop(columns=["datetime"]).values
    total_samples = len(values)

    print(f"Total timesteps: {total_samples}")

    # ------------------------------------------------
    # Chronological split (STRICT)
    # ------------------------------------------------
    train_end = int(total_samples * 0.70)
    val_end = int(total_samples * 0.85)

    train_data = values[:train_end]
    val_data = values[train_end:val_end]
    test_data = values[val_end:]

    print(f"Train timesteps: {len(train_data)}")
    print(f"Validation timesteps: {len(val_data)}")
    print(f"Test timesteps: {len(test_data)}")

    # ------------------------------------------------
    # Sliding windows
    # ------------------------------------------------
    X_train, y_train = create_sliding_windows(train_data)
    X_val, y_val = create_sliding_windows(val_data)
    X_test, y_test = create_sliding_windows(test_data)

    print("Sliding windows created")

    # ------------------------------------------------
    # Save datasets
    # ------------------------------------------------
    np.save(output_dir / "train.npy", {"X": X_train, "y": y_train}, allow_pickle=True)
    np.save(output_dir / "val.npy", {"X": X_val, "y": y_val}, allow_pickle=True)
    np.save(output_dir / "test.npy", {"X": X_test, "y": y_test}, allow_pickle=True)


    print("Saved:")
    print(" - data/processed/train.npy")
    print(" - data/processed/val.npy")
    print(" - data/processed/test.npy")

    print("Sliding window generation completed successfully.")


if __name__ == "__main__":
    generate_train_val_test()
