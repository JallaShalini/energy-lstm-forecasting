import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))


import numpy as np
from pathlib import Path
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.optimizers import Adam

from src.model import build_lstm_seq2seq


def train_model():
    print("Starting model training...")

    # ------------------------------------------------
    # Paths
    # ------------------------------------------------
    project_root = Path(__file__).resolve().parents[1]

    train_path = project_root / "data" / "processed" / "train.npy"
    val_path = project_root / "data" / "processed" / "val.npy"
    model_path = project_root / "models" / "lstm_seq2seq.h5"

    # ------------------------------------------------
    # Load training & validation data
    # ------------------------------------------------
    print("Loading training data...")
    train_data = np.load(train_path, allow_pickle=True).item()
    X_train, y_train = train_data["X"], train_data["y"]

    print("Loading validation data...")
    val_data = np.load(val_path, allow_pickle=True).item()
    X_val, y_val = val_data["X"], val_data["y"]

    print(f"X_train shape: {X_train.shape}")
    print(f"y_train shape: {y_train.shape}")
    print(f"X_val shape: {X_val.shape}")
    print(f"y_val shape: {y_val.shape}")

    # ------------------------------------------------
    # Build model
    # ------------------------------------------------
    model = build_lstm_seq2seq(
        input_timesteps=X_train.shape[1],
        input_features=X_train.shape[2],
        output_timesteps=y_train.shape[1],
    )

    # ------------------------------------------------
    # Compile model
    # ------------------------------------------------
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss="mse",
    )

    model.summary()

    # ------------------------------------------------
    # Callbacks
    # ------------------------------------------------
    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True,
        verbose=1,
    )

    model_checkpoint = ModelCheckpoint(
        filepath=model_path,
        monitor="val_loss",
        save_best_only=True,
        verbose=1,
    )

    # ------------------------------------------------
    # Train model
    # ------------------------------------------------
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=50,
        batch_size=32,
        callbacks=[early_stopping, model_checkpoint],
        verbose=1,
    )

    print("Training completed.")
    print(f"Best model saved to: {model_path}")


if __name__ == "__main__":
    train_model()
