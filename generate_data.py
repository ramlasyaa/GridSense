"""
generate_data.py
----------------
Generates ONE YEAR of realistic synthetic microgrid data.

Since real grid data is protected/proprietary, we simulate a small
residential-commercial microgrid with:
  - Solar PV panels (generation depends on time of day + season)
  - Load demand (residential: morning + evening peaks)
  - Battery storage (charges from solar surplus, discharges at night)

The output is a CSV file with one row every 15 minutes.

Run:
    python generate_data.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import config


def solar_output(hour, day_of_year, noise):
    """
    Model solar generation.
    - Peak at solar noon (hour ≈ 13 accounting for tilt)
    - Seasonal variation (less in winter, more in summer)
    - Zero output at night

    Returns: power in kW (max ~50kW for a small industrial microgrid)
    """
    # Seasonal amplitude: peaks in summer (day ~172), troughs in winter
    season_factor = 0.7 + 0.3 * np.sin(2 * np.pi * (day_of_year - 80) / 365)

    # Daylight bell curve (Gaussian centered at 13:00, width ~5 hours)
    solar_angle = np.exp(-((hour - 13) ** 2) / (2 * 3.5 ** 2))

    raw = 50 * season_factor * solar_angle  # kW
    raw = max(0, raw + noise * np.random.randn())
    return round(raw, 2)


def load_demand(hour, day_of_week, noise):
    """
    Model electricity load demand.
    - Morning peak: 7–9am (people waking up, work starts)
    - Evening peak: 6–9pm (cooking, appliances, end of work)
    - Slightly lower on weekends
    - Base load always present (servers, refrigerators, etc.)

    Returns: power in kW
    """
    base = 15  # Always-on load (kW)

    # Two Gaussian peaks: morning and evening
    morning = 20 * np.exp(-((hour - 8) ** 2) / (2 * 1.5 ** 2))
    evening = 30 * np.exp(-((hour - 19) ** 2) / (2 * 2.0 ** 2))

    # Weekends are a bit different (shifted, lower commercial load)
    weekend_factor = 0.85 if day_of_week >= 5 else 1.0

    raw = (base + morning + evening) * weekend_factor
    raw = max(5, raw + noise * np.random.randn() * 3)
    return round(raw, 2)


def simulate_battery(solar_series, load_series):
    """
    Simple rule-based battery management:
    - When solar > load: charge battery with surplus
    - When solar < load: discharge battery to cover deficit
    - Respect min/max SoC limits

    Returns: list of SoC values (0 to 1) for each timestep
    """
    soc    = config.BATTERY_INITIAL_SOC
    soc_history = []
    cap    = config.BATTERY_CAPACITY_KWH
    max_kw = config.BATTERY_MAX_KW
    dt     = config.TIMESTEP_MINUTES / 60  # timestep in hours

    for solar, load in zip(solar_series, load_series):
        net_power = solar - load   # positive = surplus, negative = deficit

        if net_power > 0:
            # Surplus: charge the battery
            charge_kw  = min(net_power, max_kw)
            charge_kwh = charge_kw * dt
            soc = min(config.BATTERY_MAX_SOC, soc + charge_kwh / cap)
        else:
            # Deficit: discharge the battery
            discharge_kw  = min(abs(net_power), max_kw)
            discharge_kwh = discharge_kw * dt
            soc = max(config.BATTERY_MIN_SOC, soc - discharge_kwh / cap)

        soc_history.append(round(soc, 4))

    return soc_history


def main():
    print("=" * 55)
    print("  GridSense — Synthetic Data Generator")
    print("=" * 55)

    steps_per_day = int(24 * 60 / config.TIMESTEP_MINUTES)   # = 96 per day
    total_steps   = config.DAYS * steps_per_day

    print(f"\n  Generating {config.DAYS} days × {steps_per_day} steps/day")
    print(f"  = {total_steps:,} total data points\n")

    timestamps  = pd.date_range(
        start="2024-01-01",
        periods=total_steps,
        freq=f"{config.TIMESTEP_MINUTES}min"
    )

    solar_vals = []
    load_vals  = []

    for ts in timestamps:
        hour        = ts.hour + ts.minute / 60
        day_of_year = ts.day_of_year
        day_of_week = ts.day_of_week

        solar_vals.append(solar_output(hour, day_of_year, config.NOISE_LEVEL))
        load_vals.append(load_demand(hour, day_of_week, config.NOISE_LEVEL))

    battery_soc = simulate_battery(solar_vals, load_vals)

    # Build DataFrame
    df = pd.DataFrame({
        "timestamp":   timestamps,
        "solar_kw":    solar_vals,
        "load_kw":     load_vals,
        "battery_soc": battery_soc,
        "net_power":   [round(s - l, 2) for s, l in zip(solar_vals, load_vals)],
    })

    # Add time features (encode cyclically so model understands "23:45 ≈ 00:00")
    df["hour"]     = df["timestamp"].dt.hour + df["timestamp"].dt.minute / 60
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["day_of_week"] = df["timestamp"].dt.day_of_week
    df["month"]    = df["timestamp"].dt.month

    os.makedirs("data", exist_ok=True)
    df.to_csv(config.CSV_PATH, index=False)

    print(f"✅ Dataset saved: {config.CSV_PATH}")
    print(f"\n   Shape         : {df.shape}")
    print(f"   Date range    : {df['timestamp'].min()} → {df['timestamp'].max()}")
    print(f"\n   Avg Solar     : {df['solar_kw'].mean():.2f} kW")
    print(f"   Avg Load      : {df['load_kw'].mean():.2f} kW")
    print(f"   Avg Battery   : {df['battery_soc'].mean():.2%} SoC")

    # Quick sanity plot — one week
    print("\n📊 Saving a sample plot of the first week...")
    plot_sample(df)


def plot_sample(df):
    """Plot first 7 days to verify the generated data looks realistic."""
    os.makedirs(config.PLOT_DIR, exist_ok=True)
    week = df.head(7 * 96)   # first week

    fig, axes = plt.subplots(3, 1, figsize=(14, 8), sharex=True)

    axes[0].plot(week["timestamp"], week["solar_kw"], color="gold",   label="Solar Generation (kW)")
    axes[0].plot(week["timestamp"], week["load_kw"],  color="tomato", label="Load Demand (kW)",     alpha=0.8)
    axes[0].set_ylabel("Power (kW)")
    axes[0].legend(loc="upper right")
    axes[0].set_title("GridSense — Sample Week (First 7 Days)")
    axes[0].grid(alpha=0.3)

    axes[1].plot(week["timestamp"], week["net_power"], color="steelblue", label="Net Power (kW)")
    axes[1].axhline(0, color="black", linewidth=0.8, linestyle="--")
    axes[1].set_ylabel("Net Power (kW)")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    axes[2].plot(week["timestamp"], week["battery_soc"] * 100, color="mediumseagreen", label="Battery SoC (%)")
    axes[2].axhline(config.BATTERY_MIN_SOC * 100, color="red",   linewidth=0.8, linestyle="--", label="Min SoC")
    axes[2].axhline(config.BATTERY_MAX_SOC * 100, color="green", linewidth=0.8, linestyle="--", label="Max SoC")
    axes[2].set_ylabel("State of Charge (%)")
    axes[2].set_xlabel("Date")
    axes[2].legend()
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    path = config.PLOT_DIR + "sample_week.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"   Saved: {path}")


if __name__ == "__main__":
    main()
