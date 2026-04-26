"""
prepare_data.py
---------------
Loads the microgrid CSV, normalizes features, and builds
sliding window sequences for LSTM training.

LSTM needs data in shape: (samples, SEQUENCE_LENGTH, features)
This script creates overlapping windows across the time series.

Run after generate_data.py:
    python prepare_data.py
"""

import os
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
import config


def create_sequences(data, seq_len, forecast_horizon, target_col_idx):
    """
    Build sliding window sequences from time series data.

    For each position i:
    - Input X  : data[i : i + seq_len]            shape: (seq_len, features)
    - Output y : target[i + seq_len : i + seq_len + forecast_horizon]

    This is how we "teach" the model: "given the last 24 hours,
    predict the next 1 hour"

    Args:
        data             : 2D numpy array (timesteps, features)
        seq_len          : how many past timesteps to look at
        forecast_horizon : how many future timesteps to predict
        target_col_idx   : which column in data is the target variable

    Returns:
        X : shape (num_samples, seq_len, num_features)
        y : shape (num_samples, forecast_horizon)
    """
    X, y = [], []

    total = len(data) - seq_len - forecast_horizon + 1

    for i in range(total):
        X.append(data[i : i + seq_len])
        y.append(data[i + seq_len : i + seq_len + forecast_horizon, target_col_idx])

    return np.array(X), np.array(y)


def main():
    print("=" * 55)
    print("  GridSense — Data Preparation")
    print("=" * 55)

    # ---- Load CSV ----
    if not os.path.exists(config.CSV_PATH):
        print(f"[ERROR] Data not found at {config.CSV_PATH}")
        print("  → Run: python generate_data.py first")
        exit(1)

    df = pd.read_csv(config.CSV_PATH, parse_dates=["timestamp"])
    print(f"\n✅ Loaded: {config.CSV_PATH}  ({len(df):,} rows)")

    # ---- Select features ----
    feature_cols = config.FEATURES
    target_col   = config.TARGET

    # Check all columns exist
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        print(f"[ERROR] Missing columns: {missing}")
        exit(1)

    data = df[feature_cols].values
    target_col_idx = feature_cols.index(target_col)

    # ---- Normalize: scale all values to [0, 1] ----
    # LSTM trains better on normalized data — gradients don't explode
    scaler = MinMaxScaler()
    data_scaled = scaler.fit_transform(data)

    # Save scaler so we can inverse-transform predictions later
    os.makedirs("data", exist_ok=True)
    joblib.dump(scaler, config.SCALER_PATH)
    print(f"💾 Scaler saved: {config.SCALER_PATH}")

    # ---- Build sequences ----
    print(f"\n🔄 Building sliding window sequences...")
    print(f"   Sequence length   : {config.SEQUENCE_LENGTH} steps ({config.SEQUENCE_LENGTH * config.TIMESTEP_MINUTES // 60}h lookback)")
    print(f"   Forecast horizon  : {config.FORECAST_HORIZON} steps ({config.FORECAST_HORIZON * config.TIMESTEP_MINUTES}min ahead)")

    X, y = create_sequences(
        data_scaled,
        config.SEQUENCE_LENGTH,
        config.FORECAST_HORIZON,
        target_col_idx
    )

    print(f"\n   X shape : {X.shape}   (samples, seq_len, features)")
    print(f"   y shape : {y.shape}   (samples, forecast_horizon)")

    # ---- Train / Val / Test split (in time order — no shuffling!) ----
    # Time series must NOT be randomly shuffled — future data cannot train on past test data
    n = len(X)
    test_size = int(n * config.TEST_SPLIT)
    val_size  = int((n - test_size) * config.VALIDATION_SPLIT)
    train_size = n - test_size - val_size

    X_train = X[:train_size]
    y_train = y[:train_size]

    X_val   = X[train_size : train_size + val_size]
    y_val   = y[train_size : train_size + val_size]

    X_test  = X[train_size + val_size:]
    y_test  = y[train_size + val_size:]

    print(f"\n   Train : {len(X_train):,} samples")
    print(f"   Val   : {len(X_val):,} samples")
    print(f"   Test  : {len(X_test):,} samples")

    # ---- Save ----
    np.savez(
        "data/sequences.npz",
        X_train=X_train, y_train=y_train,
        X_val=X_val,     y_val=y_val,
        X_test=X_test,   y_test=y_test
    )
    print(f"\n💾 Sequences saved: data/sequences.npz")
    print("\n✅ Done! Next → python train.py")


if __name__ == "__main__":
    main()
