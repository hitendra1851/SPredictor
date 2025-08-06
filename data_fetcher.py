"""
Stock data fetching module
"""
import yfinance as yf
import pandas as pd
from datetime import datetime
import warnings

warnings.filterwarnings('ignore')


class StockDataFetcher:
    def __init__(self):
        self.data = None
        self.symbol = None

    def fetch_stock_data(self, symbol, period="2y"):
        """
        Fetch stock data from Yahoo Finance

        Args:
            symbol (str): Stock symbol (e.g., 'RELIANCE.NS')
            period (str): Time period ('1y', '2y', '5y', 'max')

        Returns:
            pd.DataFrame: Stock data with OHLCV columns
        """
        try:
            # Add .NS for NSE stocks if not already present
            if not symbol.endswith(('.NS', '.BO')):
                symbol += '.NS'

            self.symbol = symbol
            stock = yf.Ticker(symbol)
            data = stock.history(period=period)

            if data.empty:
                print(f"❌ No data found for {symbol}")
                return None

            # Store raw data
            self.data = data.copy()

            print(f"✅ Successfully fetched {len(data)} records for {symbol}")
            print(f"📅 Date range: {data.index[0].date()} to {data.index[-1].date()}")

            return data

        except Exception as e:
            print(f"❌ Error fetching data for {symbol}: {e}")
            return None

    def fetch_multiple_stocks(self, symbols, period="2y"):
        """
        Fetch data for multiple stocks

        Args:
            symbols (list): List of stock symbols
            period (str): Time period

        Returns:
            dict: Dictionary with symbol as key and data as value
        """
        stock_data = {}

        for symbol in symbols:
            print(f"\n📊 Fetching data for {symbol}...")
            data = self.fetch_stock_data(symbol, period)
            if data is not None:
                stock_data[symbol] = data

        print(f"\n✅ Successfully fetched data for {len(stock_data)} stocks")
        return stock_data

    def get_stock_info(self, symbol):
        """
        Get basic stock information

        Args:
            symbol (str): Stock symbol

        Returns:
            dict: Stock information
        """
        try:
            if not symbol.endswith(('.NS', '.BO')):
                symbol += '.NS'

            stock = yf.Ticker(symbol)
            info = stock.info

            return {
                'name': info.get('longName', 'N/A'),
                'sector': info.get('sector', 'N/A'),
                'industry': info.get('industry', 'N/A'),
                'market_cap': info.get('marketCap', 'N/A'),
                'currency': info.get('currency', 'N/A')
            }
        except Exception as e:
            print(f"❌ Error getting info for {symbol}: {e}")
            return None