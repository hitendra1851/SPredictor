"""
Configuration file for stock price prediction
"""

# Data fetching settings
DEFAULT_PERIOD = "2y"
DEFAULT_SYMBOLS = ["RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS"]

# Technical indicator parameters
INDICATOR_PARAMS = {
    'sma_periods': [5, 10, 20, 50, 200],
    'ema_periods': [12, 26],
    'rsi_periods': [14, 30],
    'macd_params': {'fast': 12, 'slow': 26, 'signal': 9},
    'bb_params': {'window': 20, 'num_std': 2},
    'stoch_params': {'k_window': 14, 'd_window': 3},
    'atr_window': 14,
    'williams_r_window': 14,
    'roc_window': 10,
    'volume_sma_window': 20
}

# Model preparation settings
MODEL_PARAMS = {
    'test_size': 0.2,
    'val_size': 0.15,
    'max_features': 25,
    'scaling_method': 'robust',  # 'robust' or 'standard'
    'feature_selection_method': 'mutual_info'  # 'mutual_info' or 'f_regression'
}

# Target variable mappings
TARGET_MAPPING = {
    'next_day_return': 'Next_Return',
    'next_day_direction': 'Next_Direction',
    'next_week_return': 'Next_Week_Return',
    'next_week_direction': 'Next_Week_Direction'
}

# Output settings
OUTPUT_DIR = "output"
SAVE_CHARTS = True
CHART_FORMAT = "png"  # 'png', 'jpg', 'pdf'