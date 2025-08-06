import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import warnings

warnings.filterwarnings('ignore')


class StockDataProcessor:
    def __init__(self):
        self.data = None
        self.symbol = None

    def fetch_stock_data(self, symbol, period="2y"):
        """Fetch stock data"""
        try:
            if not symbol.endswith(('.NS', '.BO')):
                symbol += '.NS'

            self.symbol = symbol
            stock = yf.Ticker(symbol)
            data = stock.history(period=period)

            if data.empty:
                print(f"No data found for {symbol}")
                return None

            self.data = data.copy()
            print(f"✅ Successfully fetched {len(data)} records for {symbol}")
            print(f"📅 Date range: {data.index[0].date()} to {data.index[-1].date()}")

            return data

        except Exception as e:
            print(f"❌ Error fetching data for {symbol}: {e}")
            return None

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

    def add_technical_indicators(self, data):
        """Add comprehensive technical indicators"""
        print("🔧 Adding technical indicators...")

        df = data.copy()

        # ============= TREND INDICATORS =============
        print("  📊 Adding trend indicators...")
        df['SMA_5'] = self.calculate_sma(df['Close'], 5)
        df['SMA_10'] = self.calculate_sma(df['Close'], 10)
        df['SMA_20'] = self.calculate_sma(df['Close'], 20)
        df['SMA_50'] = self.calculate_sma(df['Close'], 50)
        df['SMA_200'] = self.calculate_sma(df['Close'], 200)

        df['EMA_12'] = self.calculate_ema(df['Close'], 12)
        df['EMA_26'] = self.calculate_ema(df['Close'], 26)

        # MACD
        df['MACD'], df['MACD_Signal'], df['MACD_Histogram'] = self.calculate_macd(df['Close'])

        # ============= MOMENTUM INDICATORS =============
        print("  🚀 Adding momentum indicators...")
        df['RSI'] = self.calculate_rsi(df['Close'], 14)
        df['RSI_30'] = self.calculate_rsi(df['Close'], 30)

        # Stochastic
        df['Stoch_K'], df['Stoch_D'] = self.calculate_stochastic(df['High'], df['Low'], df['Close'])

        # Williams %R
        df['Williams_R'] = self.calculate_williams_r(df['High'], df['Low'], df['Close'])

        # Rate of Change
        df['ROC'] = df['Close'].pct_change(periods=10) * 100

        # ============= VOLATILITY INDICATORS =============
        print("  📈 Adding volatility indicators...")
        # Bollinger Bands
        df['BB_Upper'], df['BB_Middle'], df['BB_Lower'] = self.calculate_bollinger_bands(df['Close'])
        df['BB_Width'] = (df['BB_Upper'] - df['BB_Lower']) / df['BB_Middle']
        df['BB_Position'] = (df['Close'] - df['BB_Lower']) / (df['BB_Upper'] - df['BB_Lower'])

        # Average True Range
        df['ATR'] = self.calculate_atr(df['High'], df['Low'], df['Close'])

        # ============= VOLUME INDICATORS =============
        print("  📊 Adding volume indicators...")
        df['OBV'] = self.calculate_obv(df['Close'], df['Volume'])
        df['Volume_SMA'] = self.calculate_sma(df['Volume'], 20)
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
        df['Volatility_10'] = df['Price_Change_Pct'].rolling(10).std()
        df['Volatility_20'] = df['Price_Change_Pct'].rolling(20).std()
        df['Volatility_50'] = df['Price_Change_Pct'].rolling(50).std()

        # ============= LAGGED FEATURES =============
        print("  ⏰ Adding lagged features...")
        df['Close_Lag1'] = df['Close'].shift(1)
        df['Close_Lag2'] = df['Close'].shift(2)
        df['Volume_Lag1'] = df['Volume'].shift(1)
        df['RSI_Lag1'] = df['RSI'].shift(1)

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

    def clean_data(self, df):
        """Clean and preprocess the data"""
        print("🧹 Cleaning data...")

        # Remove rows with too many NaN values
        important_cols = ['SMA_200', 'RSI', 'MACD', 'BB_Upper']
        available_cols = [col for col in important_cols if col in df.columns]
        df_clean = df.dropna(subset=available_cols)

        # Fill remaining NaN values
        df_clean = df_clean.ffill().bfill()

        # Remove infinite values
        df_clean = df_clean.replace([np.inf, -np.inf], np.nan)
        df_clean = df_clean.dropna()

        print(f"✅ Data cleaned. Shape: {df_clean.shape}")
        print(f"📊 Records removed due to NaN: {len(df) - len(df_clean)}")

        return df_clean

    def create_feature_summary(self, df):
        """Create a summary of all features"""
        feature_groups = {
            'Price_Features': [col for col in df.columns if
                               any(x in col for x in ['Close', 'Open', 'High', 'Low', 'Price'])],
            'Volume_Features': [col for col in df.columns if 'Volume' in col or col in ['OBV', 'VWAP']],
            'Trend_Features': [col for col in df.columns if any(x in col for x in ['SMA', 'EMA', 'MACD'])],
            'Momentum_Features': [col for col in df.columns if
                                  any(x in col for x in ['RSI', 'Stoch', 'Williams', 'ROC'])],
            'Volatility_Features': [col for col in df.columns if any(x in col for x in ['BB_', 'ATR', 'Volatility'])],
            'Target_Variables': [col for col in df.columns if 'Next_' in col]
        }

        print("\n📊 FEATURE SUMMARY")
        print("=" * 50)
        total_features = 0
        for group, features in feature_groups.items():
            print(f"\n{group}: {len(features)} features")
            total_features += len(features)
            for feature in features[:5]:
                print(f"  • {feature}")
            if len(features) > 5:
                print(f"  ... and {len(features) - 5} more")

        print(f"\n🎯 Total Features Created: {total_features}")
        return feature_groups


def plot_enhanced_analysis(df, symbol):
    """Create enhanced visualization"""
    fig, axes = plt.subplots(4, 1, figsize=(15, 16))

    # Plot 1: Price, SMA, and Bollinger Bands
    axes[0].plot(df.index, df['Close'], label='Close Price', linewidth=2, color='black')
    axes[0].plot(df.index, df['SMA_20'], label='SMA 20', alpha=0.7, color='blue')
    axes[0].plot(df.index, df['SMA_50'], label='SMA 50', alpha=0.7, color='red')

    if 'BB_Upper' in df.columns:
        axes[0].fill_between(df.index, df['BB_Upper'], df['BB_Lower'], alpha=0.2, color='gray', label='Bollinger Bands')
    if 'VWAP' in df.columns:
        axes[0].plot(df.index, df['VWAP'], label='VWAP', alpha=0.8, color='orange')

    axes[0].set_title(f'{symbol} - Enhanced Price Analysis')
    axes[0].set_ylabel('Price (INR)')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Plot 2: RSI and Stochastic
    ax2_twin = axes[1].twinx()
    axes[1].plot(df.index, df['RSI'], label='RSI', color='purple', linewidth=2)
    axes[1].axhline(y=70, color='r', linestyle='--', alpha=0.7, label='Overbought')
    axes[1].axhline(y=30, color='g', linestyle='--', alpha=0.7, label='Oversold')
    axes[1].set_ylabel('RSI', color='purple')
    axes[1].set_ylim(0, 100)

    if 'Stoch_K' in df.columns:
        ax2_twin.plot(df.index, df['Stoch_K'], label='Stoch %K', color='orange', alpha=0.7)
        ax2_twin.plot(df.index, df['Stoch_D'], label='Stoch %D', color='red', alpha=0.7)
        ax2_twin.set_ylabel('Stochastic', color='orange')
        ax2_twin.set_ylim(0, 100)

    axes[1].set_title('Momentum Indicators: RSI & Stochastic')
    axes[1].legend(loc='upper left')
    if 'Stoch_K' in df.columns:
        ax2_twin.legend(loc='upper right')
    axes[1].grid(True, alpha=0.3)

    # Plot 3: MACD
    axes[2].plot(df.index, df['MACD'], label='MACD', color='blue', linewidth=2)
    axes[2].plot(df.index, df['MACD_Signal'], label='Signal Line', color='red', linewidth=2)
    axes[2].bar(df.index, df['MACD_Histogram'], label='Histogram', alpha=0.6, color='gray')
    axes[2].axhline(y=0, color='black', linestyle='-', alpha=0.3)
    axes[2].set_title('MACD')
    axes[2].set_ylabel('MACD')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    # Plot 4: Volume Analysis
    axes[3].bar(df.index, df['Volume'], alpha=0.6, color='lightblue', label='Volume')
    axes[3].plot(df.index, df['Volume_SMA'], color='red', linewidth=2, label='Volume SMA')

    if 'OBV' in df.columns:
        ax4_twin = axes[3].twinx()
        ax4_twin.plot(df.index, df['OBV'], color='green', linewidth=2, label='OBV')
        ax4_twin.set_ylabel('OBV', color='green')
        ax4_twin.legend(loc='upper right')

    axes[3].set_title('Volume Analysis')
    axes[3].set_ylabel('Volume', color='blue')
    axes[3].set_xlabel('Date')
    axes[3].legend(loc='upper left')
    axes[3].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


# Test the processor
if __name__ == "__main__":
    processor = StockDataProcessor()
    symbol = "RELIANCE.NS"
    print(f"🚀 Processing {symbol}")
    print("=" * 60)

    raw_data = processor.fetch_stock_data(symbol, period="2y")

    if raw_data is not None:
        enhanced_data = processor.add_technical_indicators(raw_data)
        clean_data = processor.clean_data(enhanced_data)
        feature_groups = processor.create_feature_summary(clean_data)

        print(f"\n📈 BASIC ANALYSIS")
        print("=" * 50)
        print(f"Final dataset shape: {clean_data.shape}")
        print(f"Date range: {clean_data.index[0].date()} to {clean_data.index[-1].date()}")

        # Show sample data
        columns_to_show = ['Close', 'SMA_20', 'RSI', 'MACD', 'BB_Position', 'Next_Return', 'Next_Direction']
        available_columns = [col for col in columns_to_show if col in clean_data.columns]
        print(f"\n📋 SAMPLE DATA (Last 5 rows)")
        print(clean_data[available_columns].tail())

        # Basic statistics
        print(f"\n📊 TARGET VARIABLE STATISTICS")
        print(f"Next day return - Mean: {clean_data['Next_Return'].mean():.4f}")
        print(f"Next day return - Std: {clean_data['Next_Return'].std():.4f}")
        print(f"Direction accuracy if always predicting UP: {clean_data['Next_Direction'].mean():.3f}")
        print(f"Direction accuracy if always predicting DOWN: {1 - clean_data['Next_Direction'].mean():.3f}")

        # Visualize
        print(f"\n📊 Creating enhanced visualizations...")
        plot_enhanced_analysis(clean_data.tail(252), symbol)

        # Save data
        clean_data.to_csv(f"{symbol.replace('.NS', '')}_processed_data.csv")
        print(f"\n💾 Data saved to {symbol.replace('.NS', '')}_processed_data.csv")