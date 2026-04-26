# ============================================================
# GridSense — Configuration
# Energy Management for Battery Storage Microgrids
# ============================================================

# --- Data Settings ---
# If you have real data, point CSV_PATH to it
# Otherwise, run generate_data.py to create synthetic data
CSV_PATH            = "data/microgrid_data.csv"

# Synthetic data settings (used only by generate_data.py)
DAYS                = 365           # Days of data to generate
TIMESTEP_MINUTES    = 15            # Data resolution: every 15 minutes
NOISE_LEVEL         = 0.05          # Add realistic random noise (5%)

# --- Battery Settings (for simulation) ---
BATTERY_CAPACITY_KWH = 100.0        # Max battery storage capacity
BATTERY_MAX_KW       = 30.0         # Max charge/discharge rate per timestep
BATTERY_INITIAL_SOC  = 0.5          # Starting state of charge (50%)
BATTERY_MIN_SOC      = 0.1          # Don't discharge below 10%
BATTERY_MAX_SOC      = 0.95         # Don't charge above 95%

# --- LSTM Model Settings ---
SEQUENCE_LENGTH     = 96            # Use past 96 timesteps (= 24 hours) to predict
FORECAST_HORIZON    = 4             # Predict next 4 timesteps (= 1 hour ahead)
FEATURES            = [             # Input columns from the CSV
    "solar_kw",
    "load_kw",
    "battery_soc",
    "hour_sin",                     # Encoded hour (captures time-of-day cycles)
    "hour_cos",
]
TARGET              = "load_kw"     # What we're predicting

# --- Training ---
EPOCHS              = 50
BATCH_SIZE          = 64
LEARNING_RATE       = 0.001
VALIDATION_SPLIT    = 0.1
TEST_SPLIT          = 0.15          # 15% held out for final test

# --- LSTM Architecture ---
LSTM_LAYERS         = [128, 64, 32] # 3 stacked LSTM layers (decreasing size)
DROPOUT_RATE        = 0.2

# --- Paths ---
MODEL_PATH          = "gridsense_model.h5"
SCALER_PATH         = "data/scaler.pkl"
PLOT_DIR            = "results/"
