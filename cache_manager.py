"""
Real-time data caching for improved performance - FIXED VERSION
"""
import streamlit as st
import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta
import pickle
import os
import hashlib

# Move cached functions outside the class to fix the hashing error
@st.cache_data(ttl=60)  # 1 minute cache for live prices
def get_live_price_cached(symbol):
    """Get real-time stock price with caching - FIXED"""
    try:
        ticker = yf.Ticker(symbol)
        data = ticker.history(period="2d", interval="1m")

        if len(data) >= 2:
            current_price = data['Close'].iloc[-1]
            prev_price = data['Close'].iloc[-2]
            change = current_price - prev_price
            change_pct = (change / prev_price) * 100

            return {
                'symbol': symbol,
                'price': current_price,
                'change': change,
                'change_pct': change_pct,
                'timestamp': datetime.now(),
                'volume': data['Volume'].iloc[-1],
                'high': data['High'].iloc[-1],
                'low': data['Low'].iloc[-1]
            }
    except Exception as e:
        print(f"Error fetching live price for {symbol}: {e}")

    return None

@st.cache_data(ttl=300)  # 5 minute cache for historical data
def get_historical_data_cached(symbol, period="1mo"):
    """Get historical data with caching - FIXED"""
    try:
        ticker = yf.Ticker(symbol)
        data = ticker.history(period=period)

        if len(data) > 0:
            return data
    except Exception as e:
        print(f"Error fetching historical data for {symbol}: {e}")

    return None

@st.cache_data(ttl=3600)  # 1 hour cache for technical indicators
def get_technical_indicators_cached(symbol, period="6mo"):
    """Get technical indicators with caching - FIXED"""
    try:
        # Get historical data first
        historical_data = get_historical_data_cached(symbol, period)

        if historical_data is not None:
            # Import here to avoid circular imports
            try:
                from technical_indicators import TechnicalIndicators
                indicator_calc = TechnicalIndicators()
                enhanced_data = indicator_calc.add_all_indicators(historical_data)
                return enhanced_data
            except ImportError:
                # Fallback: return basic technical indicators
                return calculate_basic_indicators(historical_data)

    except Exception as e:
        print(f"Error calculating technical indicators for {symbol}: {e}")

    return None

def calculate_basic_indicators(data):
    """Calculate basic technical indicators as fallback"""
    try:
        # Simple Moving Averages
        data['SMA_20'] = data['Close'].rolling(20).mean()
        data['SMA_50'] = data['Close'].rolling(50).mean()

        # RSI
        delta = data['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        data['RSI_14'] = 100 - (100 / (1 + rs))

        # MACD
        exp1 = data['Close'].ewm(span=12, adjust=False).mean()
        exp2 = data['Close'].ewm(span=26, adjust=False).mean()
        data['MACD'] = exp1 - exp2
        data['MACD_Signal'] = data['MACD'].ewm(span=9, adjust=False).mean()

        return data
    except Exception as e:
        print(f"Error calculating basic indicators: {e}")
        return data

class CacheManager:
    def __init__(self, cache_dir="cache"):
        self.cache_dir = cache_dir
        if not os.path.exists(cache_dir):
            os.makedirs(cache_dir)

    def get_live_price(self, symbol):
        """Get real-time stock price - calls cached function"""
        return get_live_price_cached(symbol)

    def get_historical_data(self, symbol, period="1mo"):
        """Get historical data - calls cached function"""
        return get_historical_data_cached(symbol, period)

    def get_technical_indicators(self, symbol, period="6mo"):
        """Get technical indicators - calls cached function"""
        return get_technical_indicators_cached(symbol, period)

    def clear_cache(self, symbol=None):
        """Clear cache for specific symbol or all"""
        if symbol:
            # Clear Streamlit cache for specific symbol
            get_live_price_cached.clear()
            get_historical_data_cached.clear()
            get_technical_indicators_cached.clear()
        else:
            # Clear all Streamlit cache
            st.cache_data.clear()

    def get_cache_stats(self):
        """Get cache statistics"""
        try:
            cache_files = os.listdir(self.cache_dir) if os.path.exists(self.cache_dir) else []
            total_size = sum(os.path.getsize(os.path.join(self.cache_dir, f)) for f in cache_files) if cache_files else 0

            return {
                'total_files': len(cache_files),
                'total_size_mb': total_size / (1024 * 1024),
                'oldest_file': min([datetime.fromtimestamp(os.path.getmtime(os.path.join(self.cache_dir, f)))
                                   for f in cache_files], default=datetime.now()) if cache_files else datetime.now(),
                'newest_file': max([datetime.fromtimestamp(os.path.getmtime(os.path.join(self.cache_dir, f)))
                                   for f in cache_files], default=datetime.now()) if cache_files else datetime.now()
            }
        except Exception as e:
            print(f"Error getting cache stats: {e}")
            return {
                'total_files': 0,
                'total_size_mb': 0.0,
                'oldest_file': datetime.now(),
                'newest_file': datetime.now()
            }

# Singleton pattern to ensure one cache manager instance
@st.cache_resource
def get_cache_manager():
    """Get cached CacheManager instance"""
    return CacheManager()