"""
Data processing and cleaning module
"""
import pandas as pd
import numpy as np
from technical_indicators import TechnicalIndicators


class DataProcessor:
    def __init__(self):
        self.indicator_calculator = TechnicalIndicators()

    def clean_data(self, df):
        """
        Clean and preprocess the data

        Args:
            df (pd.DataFrame): Raw data with technical indicators

        Returns:
            pd.DataFrame: Cleaned data
        """
        print("🧹 Cleaning data...")

        # Remove rows with too many NaN values
        important_cols = ['SMA_200', 'RSI_14', 'MACD', 'BB_Upper']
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
        """
        Create a summary of all features by category

        Args:
            df (pd.DataFrame): Processed data

        Returns:
            dict: Feature groups
        """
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

    def process_stock_data(self, raw_data):
        """
        Complete data processing pipeline

        Args:
            raw_data (pd.DataFrame): Raw stock data

        Returns:
            tuple: (processed_data, feature_groups)
        """
        # Add technical indicators
        enhanced_data = self.indicator_calculator.add_all_indicators(raw_data)

        # Clean data
        clean_data = self.clean_data(enhanced_data)

        # Create feature summary
        feature_groups = self.create_feature_summary(clean_data)

        return clean_data, feature_groups