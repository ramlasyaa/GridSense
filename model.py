"""
model.py
--------
Dense (stacked) LSTM model for energy demand forecasting.

Why LSTM for time series?
- Energy data has strong time patterns: daily cycles, weekly patterns, seasons
- LSTM has a "memory" — it remembers what happened hours or days ago
- Standard ML (random forest, linear regression) treats each timestep
  independently — LSTM explicitly models the order and dependencies in time

Why STACKED / DENSE LSTM?
- Single LSTM: learns basic temporal patterns (e.g., "load goes up at 7am")
- Stacked LSTM: each layer learns at a different level of abstraction
    Layer 1 → short-term patterns (15-minute spikes)
    Layer 2 → hourly patterns (morning peak)
    Layer 3 → daily structure (full day cycle)
- More layers = richer representations, but needs more data

Input shape : (batch, SEQUENCE_LENGTH, num_features)
Output shape: (batch, FORECAST_HORIZON)
"""

from tensorflow.keras import layers, models, Input
import config


def build_model(input_shape):
    """
    Build a stacked (dense) LSTM model.

    Args:
        input_shape: (SEQUENCE_LENGTH, num_features)
                     e.g. (96, 5) = 24 hours of 5-feature data

    Returns:
        Compiled Keras model
    """
    model = models.Sequential(name="GridSense_LSTM")

    model.add(Input(shape=input_shape))

    # --- LSTM Layer 1 (return_sequences=True because next LSTM needs sequences) ---
    model.add(layers.LSTM(
        units=config.LSTM_LAYERS[0],
        return_sequences=True,   # Pass full output to next LSTM layer
        name="lstm_1"
    ))
    model.add(layers.Dropout(config.DROPOUT_RATE))

    # --- LSTM Layer 2 ---
    model.add(layers.LSTM(
        units=config.LSTM_LAYERS[1],
        return_sequences=True,
        name="lstm_2"
    ))
    model.add(layers.Dropout(config.DROPOUT_RATE))

    # --- LSTM Layer 3 (final — return_sequences=False, we only need the last output) ---
    model.add(layers.LSTM(
        units=config.LSTM_LAYERS[2],
        return_sequences=False,
        name="lstm_3"
    ))
    model.add(layers.Dropout(config.DROPOUT_RATE))

    # --- Dense layers to map LSTM output to forecast ---
    model.add(layers.Dense(64, activation="relu"))
    model.add(layers.Dense(32, activation="relu"))

    # Output: predict FORECAST_HORIZON timesteps ahead
    model.add(layers.Dense(config.FORECAST_HORIZON, name="forecast_output"))

    model.compile(
        optimizer="adam",
        loss="mse",              # Mean Squared Error — standard for regression
        metrics=["mae"]          # Also track Mean Absolute Error
    )

    return model


if __name__ == "__main__":
    dummy_shape = (config.SEQUENCE_LENGTH, len(config.FEATURES))
    model = build_model(dummy_shape)
    model.summary()
    print(f"\n  Input  : {dummy_shape} → (sequence_length, num_features)")
    print(f"  Output : ({config.FORECAST_HORIZON},) → next {config.FORECAST_HORIZON} timesteps")
