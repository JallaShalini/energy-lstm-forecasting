import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error

from tensorflow.keras.models import load_model


def mean_absolute_percentage_error(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    return np.mean(np.abs((y_true - y_pred) / y_true)) * 100


def evaluate_model():
    print("Starting evaluation...")

    # ------------------------------------------------
    # Paths
    # ------------------------------------------------
    test_path = PROJECT_ROOT / "data" / "processed" / "test.npy"
    model_path = PROJECT_ROOT / "models" / "lstm_seq2seq.h5"
    scaler_path = PROJECT_ROOT / "models" / "scaler.pkl"
    figures_dir = PROJECT_ROOT / "reports" / "figures"
    metrics_path = PROJECT_ROOT / "reports" / "metrics.txt"

    figures_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------
    # Load test data
    # ------------------------------------------------
    test_data = np.load(test_path, allow_pickle=True).item()
    X_test, y_test = test_data["X"], test_data["y"]

    print(f"X_test shape: {X_test.shape}")
    print(f"y_test shape: {y_test.shape}")

    # ------------------------------------------------
    # Load model and scaler
    # ------------------------------------------------
    model = load_model(model_path, compile=False)

    scaler = joblib.load(scaler_path)

    # ------------------------------------------------
    # Predict
    # ------------------------------------------------
    y_pred_scaled = model.predict(X_test)

    # ------------------------------------------------
    # Inverse transform (important)
    # ------------------------------------------------
    y_test_inv = scaler.inverse_transform(y_test)
    y_pred_inv = scaler.inverse_transform(y_pred_scaled)

    # Flatten for metrics
    y_test_flat = y_test_inv.flatten()
    y_pred_flat = y_pred_inv.flatten()

    # ------------------------------------------------
    # Metrics
    # ------------------------------------------------
    mae = mean_absolute_error(y_test_flat, y_pred_flat)
    rmse = np.sqrt(mean_squared_error(y_test_flat, y_pred_flat))
    mape = mean_absolute_percentage_error(y_test_flat, y_pred_flat)

    print(f"MAE  : {mae:.3f}")
    print(f"RMSE : {rmse:.3f}")
    print(f"MAPE : {mape:.2f}%")

    # Save metrics
    with open(metrics_path, "w") as f:
        f.write(f"MAE  : {mae:.3f}\n")
        f.write(f"RMSE : {rmse:.3f}\n")
        f.write(f"MAPE : {mape:.2f}%\n")

    # ------------------------------------------------
    # Visualization 1: Actual vs Predicted
    # ------------------------------------------------
    plt.figure(figsize=(12, 5))
    plt.plot(y_test_flat[:500], label="Actual")
    plt.plot(y_pred_flat[:500], label="Predicted")
    plt.title("Actual vs Predicted Energy Consumption")
    plt.legend()
    plt.tight_layout()
    plt.savefig(figures_dir / "test_actual_vs_pred.png")
    plt.close()

    # ------------------------------------------------
    # Residuals
    # ------------------------------------------------
    residuals = y_test_flat - y_pred_flat

    # Residual distribution
    plt.figure(figsize=(8, 5))
    plt.hist(residuals, bins=50)
    plt.title("Residual Distribution")
    plt.tight_layout()
    plt.savefig(figures_dir / "residual_distribution.png")
    plt.close()

    # Residuals vs time
    plt.figure(figsize=(12, 5))
    plt.plot(residuals[:500])
    plt.title("Residuals vs Time")
    plt.tight_layout()
    plt.savefig(figures_dir / "residuals_vs_time.png")
    plt.close()

    print("Evaluation completed successfully.")
    print(f"Metrics saved to: {metrics_path}")
    print("Plots saved to reports/figures/")


if __name__ == "__main__":
    evaluate_model()
