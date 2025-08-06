"""
Technical indicators calculation module
"""
import pandas as pd
import numpy as np
from config import INDICATOR_PARAMS


class TechnicalIndicators:
    def __init__(self):
        self.params = INDICATOR_PARAMS

    def calculate_sma(self, data, window):
        """Simple Moving Average"""
        return data.rolling(window=window).mean()

    def calculate_ema(self, data, window):
        """Exponential Moving Average"""
        return data.ewm(span=window, adjust=False).mean()

    def calculate_rsi(self, data, window=14):
        """Relative Strength Index"""
        delta = data.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi

    def calculate_macd(self, data, fast=12, slow=26, signal=9):
        """MACD Indicator"""
        ema_fast = self.calculate_ema(data, fast)
        ema_slow = self.calculate_ema(data, slow)
        macd = ema_fast - ema_slow
        signal_line = self.calculate_ema(macd, signal)
        histogram = macd - signal_line
        return macd, signal_line, histogram

    def calculate_bollinger_bands(self, data, window=20, num_std=2):
        """Bollinger Bands"""
        sma = self.calculate_sma(data, window)
        std = data.rolling(window=window).std()
        upper_band = sma + (std * num_std)
        lower_band = sma - (std * num_std)
        return upper_band, sma, lower_band

    def calculate_stochastic(self, high, low, close, k_window=14, d_window=3):
        """Stochastic Oscillator"""
        lowest_low = low.rolling(window=k_window).min()
        highest_high = high.rolling(window=k_window).max()
        k_percent = 100 * ((close - lowest_low) / (highest_high - lowest_low))
        d_percent = k_percent.rolling(window=d_window).mean()
        return k_percent, d_percent

    def calculate_williams_r(self, high, low, close, window=14):
        """Williams %R"""
        highest_high = high.rolling(window=window).max()
        lowest_low = low.rolling(window=window).min()
        wr = -100 * ((highest_high - close) / (highest_high - lowest_low))
        return wr

    def calculate_atr(self, high, low, close, window=14):
        """Average True Range"""
        high_low = high - low
        high_close = np.abs(high - close.shift())
        low_close = np.abs(low - close.shift())
        true_range = np.maximum(high_low, np.maximum(high_close, low_close))
        atr = true_range.rolling(window=window).mean()
        return atr

    def calculate_obv(self, close, volume):
        """On Balance Volume"""
        obv = [0]
        for i in range(1, len(close)):
            if close.iloc[i] > close.iloc[i - 1]:
                obv.append(obv[-1] + volume.iloc[i])
            elif close.iloc[i] < close.iloc[i - 1]:
                obv.append(obv[-1] - volume.iloc[i])
            else:
                obv.append(obv[-1])
        return pd.Series(obv, index=close.index)

    def calculate_vwap(self, high, low, close, volume):
        """Volume Weighted Average Price"""
        typical_price = (high + low + close) / 3
        vwap = (typical_price * volume).cumsum() / volume.cumsum()
        return vwap

    def add_all_indicators(self, data):
        """
        Add all technical indicators to the dataset

        Args:
            data (pd.DataFrame): Stock data with OHLCV columns

        Returns:
            pd.DataFrame: Data with technical indicators added
        """
        print("🔧 Adding technical indicators...")
        df = data.copy()

        # ============= TREND INDICATORS =============
        print("  📊 Adding trend indicators...")
        for period in self.params['sma_periods']:
            df[f'SMA_{period}'] = self.calculate_sma(df['Close'], period)

        for period in self.params['ema_periods']:
            df[f'EMA_{period}'] = self.calculate_ema(df['Close'], period)

        # MACD
        macd_params = self.params['macd_params']
        df['MACD'], df['MACD_Signal'], df['MACD_Histogram'] = self.calculate_macd(
            df['Close'], **macd_params
        )

        # ============= MOMENTUM INDICATORS =============
        print("  🚀 Adding momentum indicators...")
        for period in self.params['rsi_periods']:
            df[f'RSI_{period}'] = self.calculate_rsi(df['Close'], period)

        # Stochastic
        stoch_params = self.params['stoch_params']
        df['Stoch_K'], df['Stoch_D'] = self.calculate_stochastic(
            df['High'], df['Low'], df['Close'], **stoch_params
        )

        # Williams %R
        df['Williams_R'] = self.calculate_williams_r(
            df['High'], df['Low'], df['Close'], self.params['williams_r_window']
        )

        # Rate of Change
        df['ROC'] = df['Close'].pct_change(periods=self.params['roc_window']) * 100

        # ============= VOLATILITY INDICATORS =============
        print("  📈 Adding volatility indicators...")
        bb_params = self.params['bb_params']
        df['BB_Upper'], df['BB_Middle'], df['BB_Lower'] = self.calculate_bollinger_bands(
            df['Close'], **bb_params
        )
        df['BB_Width'] = (df['BB_Upper'] - df['BB_Lower']) / df['BB_Middle']
        df['BB_Position'] = (df['Close'] - df['BB_Lower']) / (df['BB_Upper'] - df['BB_Lower'])

        # Average True Range
        df['ATR'] = self.calculate_atr(
            df['High'], df['Low'], df['Close'], self.params['atr_window']
        )

        # ============= VOLUME INDICATORS =============
        print("  📊 Adding volume indicators...")
        df['OBV'] = self.calculate_obv(df['Close'], df['Volume'])
        df['Volume_SMA'] = self.calculate_sma(df['Volume'], self.params['volume_sma_window'])
        df['Volume_Ratio'] = df['Volume'] / df['Volume_SMA']
        df['VWAP'] = self.calculate_vwap(df['High'], df['Low'], df['Close'], df['Volume'])

        # ============= PRICE ACTION FEATURES =============
        print("  💰 Adding price action features...")
        df['Price_Change'] = df['Close'].diff()
        df['Price_Change_Pct'] = df['Close'].pct_change()
        df['Log_Returns'] = np.log(df['Close'] / df['Close'].shift(1))

        # High-Low spread
        df['HL_Spread'] = df['High'] - df['Low']
        df['HL_Spread_Pct'] = df['HL_Spread'] / df['Close']

        # Open-Close relationship
        df['OC_Spread'] = df['Close'] - df['Open']
        df['OC_Spread_Pct'] = df['OC_Spread'] / df['Open']

        # ============= VOLATILITY MEASURES =============
        print("  📊 Adding volatility measures...")
        for window in [10, 20, 50]:
            df[f'Volatility_{window}'] = df['Price_Change_Pct'].rolling(window).std()

        # ============= LAGGED FEATURES =============
        print("  ⏰ Adding lagged features...")
        df['Close_Lag1'] = df['Close'].shift(1)
        df['Close_Lag2'] = df['Close'].shift(2)
        df['Volume_Lag1'] = df['Volume'].shift(1)
        df['RSI_14_Lag1'] = df['RSI_14'].shift(1)

        # ============= TARGET VARIABLES =============
        print("  🎯 Adding target variables...")
        df['Next_Close'] = df['Close'].shift(-1)
        df['Next_Return'] = df['Next_Close'] / df['Close'] - 1
        df['Next_Direction'] = (df['Next_Return'] > 0).astype(int)
        df['Next_Week_Close'] = df['Close'].shift(-5)
        df['Next_Week_Return'] = df['Next_Week_Close'] / df['Close'] - 1
        df['Next_Week_Direction'] = (df['Next_Week_Return'] > 0).astype(int)

        print(f"✅ Added {len(df.columns) - len(data.columns)} technical indicators")
        return df