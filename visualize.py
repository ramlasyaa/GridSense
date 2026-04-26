"""
visualize.py
------------
Loads the trained model and plots forecast vs actual values.
Also shows the full microgrid profile: solar, load, battery, and net power.

Run after training:
    python visualize.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf
import joblib
import config


def plot_forecast_vs_actual(model, X_test, y_test, scaler, n_samples=200):
    """
    Plot the model's predictions vs actual values on the test set.

    Since values are normalized, we need to inverse_transform them
    back to the original kW scale.
    """
    os.makedirs(config.PLOT_DIR, exist_ok=True)

    # Predict on test set
    y_pred = model.predict(X_test[:n_samples], verbose=0)

    # Inverse transform: create dummy arrays of correct shape for scaler
    n_features = len(config.FEATURES)
    target_idx = config.FEATURES.index(config.TARGET)

    def inverse_target(values):
        """Inverse-transform a 1D array of target values."""
        dummy = np.zeros((len(values), n_features))
        dummy[:, target_idx] = values
        return scaler.inverse_transform(dummy)[:, target_idx]

    # Only take first step of forecast for plotting
    actual = inverse_target(y_test[:n_samples, 0])
    predicted = inverse_target(y_pred[:n_samples, 0])

    # Plot
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(actual,    label="Actual Load (kW)",    color="tomato",    linewidth=1.2)
    ax.plot(predicted, label="Predicted Load (kW)", color="steelblue", linewidth=1.2, linestyle="--")
    ax.set_title(f"GridSense — LSTM Energy Demand Forecast (first {n_samples} test samples)")
    ax.set_xlabel("Timestep (15 min each)")
    ax.set_ylabel("Load Demand (kW)")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()

    path = config.PLOT_DIR + "forecast_vs_actual.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"📊 Forecast plot saved: {path}")

    # Calculate and print metrics in original scale
    mae  = np.mean(np.abs(actual - predicted))
    rmse = np.sqrt(np.mean((actual - predicted) ** 2))
    mape = np.mean(np.abs((actual - predicted) / (actual + 1e-6))) * 100

    print(f"\n   Real-scale Metrics (kW):")
    print(f"   MAE  : {mae:.2f} kW")
    print(f"   RMSE : {rmse:.2f} kW")
    print(f"   MAPE : {mape:.2f}%")


def plot_full_profile():
    """Plot a full week of the microgrid (solar, load, battery, net power)."""
    if not os.path.exists(config.CSV_PATH):
        print("[Skip] CSV not found — run generate_data.py first")
        return

    df = pd.read_csv(config.CSV_PATH, parse_dates=["timestamp"])
    week = df.head(7 * 96)

    fig, axes = plt.subplots(3, 1, figsize=(15, 9), sharex=True)
    fig.suptitle("GridSense — Microgrid Profile (1 Week)", fontsize=13, fontweight="bold")

    axes[0].fill_between(week["timestamp"], week["solar_kw"], alpha=0.4, color="gold", label="Solar (kW)")
    axes[0].plot(week["timestamp"], week["load_kw"], color="tomato", label="Load (kW)", linewidth=1)
    axes[0].set_ylabel("Power (kW)")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    net = week["net_power"]
    axes[1].fill_between(week["timestamp"], net, where=(net >= 0), color="seagreen", alpha=0.5, label="Surplus (Solar > Load)")
    axes[1].fill_between(week["timestamp"], net, where=(net < 0),  color="tomato",   alpha=0.5, label="Deficit (Load > Solar)")
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_ylabel("Net Power (kW)")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    axes[2].plot(week["timestamp"], week["battery_soc"] * 100, color="mediumslateblue", label="Battery SoC (%)")
    axes[2].axhline(config.BATTERY_MIN_SOC * 100, color="red",   linewidth=0.8, linestyle="--", label="Min SoC (10%)")
    axes[2].axhline(config.BATTERY_MAX_SOC * 100, color="green", linewidth=0.8, linestyle="--", label="Max SoC (95%)")
    axes[2].set_ylabel("SoC (%)")
    axes[2].set_xlabel("Date / Time")
    axes[2].legend()
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    path = config.PLOT_DIR + "microgrid_profile.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"📊 Microgrid profile saved: {path}")


def main():
    print("=" * 55)
    print("  GridSense — Visualization")
    print("=" * 55)

    os.makedirs(config.PLOT_DIR, exist_ok=True)

    # Load model
    if not os.path.exists(config.MODEL_PATH):
        print("[ERROR] Train the model first: python train.py")
        exit(1)

    model  = tf.keras.models.load_model(config.MODEL_PATH)
    scaler = joblib.load(config.SCALER_PATH)
    print(f"✅ Model loaded: {config.MODEL_PATH}")

    # Load test data
    data   = np.load("data/sequences.npz")
    X_test = data["X_test"]
    y_test = data["y_test"]

    print("\n📈 Plotting forecast vs actual...")
    plot_forecast_vs_actual(model, X_test, y_test, scaler)

    print("\n🔋 Plotting full microgrid profile...")
    plot_full_profile()

    print("\n✅ All plots saved to results/")


if __name__ == "__main__":
    main()
