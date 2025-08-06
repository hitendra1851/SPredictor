"""
Database management for tracking predictions and performance
"""
import sqlite3
import pandas as pd
from datetime import datetime, timedelta
import json
import os


class DatabaseManager:
    def __init__(self, db_path="stock_ai.db"):
        self.db_path = db_path
        self.init_database()

    def init_database(self):
        """Initialize database with required tables"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # Predictions table
        cursor.execute('''
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol TEXT NOT NULL,
            prediction_date DATE NOT NULL,
            target_date DATE NOT NULL,
            predicted_return REAL,
            predicted_direction INTEGER,
            actual_return REAL,
            actual_direction INTEGER,
            model_name TEXT,
            confidence REAL,
            prediction_type TEXT,  -- 'next_day' or 'next_week'
            is_verified BOOLEAN DEFAULT 0,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        ''')

        # Daily statistics table
        cursor.execute('''
        CREATE TABLE IF NOT EXISTS daily_stats (
            date DATE PRIMARY KEY,
            total_predictions INTEGER DEFAULT 0,
            unique_users INTEGER DEFAULT 0,
            unique_stocks INTEGER DEFAULT 0,
            avg_confidence REAL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        ''')

        # Performance metrics table
        cursor.execute('''
        CREATE TABLE IF NOT EXISTS performance_metrics (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            date DATE NOT NULL,
            model_name TEXT,
            accuracy_rate REAL,
            total_predictions INTEGER,
            correct_predictions INTEGER,
            avg_return_error REAL,
            directional_accuracy REAL,
            calculated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        ''')

        # User activity table
        cursor.execute('''
        CREATE TABLE IF NOT EXISTS user_activity (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT,
            symbol TEXT,
            action TEXT,  -- 'prediction', 'training', 'view'
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        ''')

        conn.commit()
        conn.close()

    def store_prediction(self, symbol, prediction_data, model_name, prediction_type='next_day'):
        """Store a prediction in the database"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        prediction_date = datetime.now().date()
        target_date = prediction_date + timedelta(days=1 if prediction_type == 'next_day' else 7)

        # Extract prediction values
        predicted_return = prediction_data.get('prediction', 0)
        predicted_direction = 1 if predicted_return > 0 else 0
        confidence = prediction_data.get('confidence', 0.5)

        cursor.execute('''
        INSERT INTO predictions 
        (symbol, prediction_date, target_date, predicted_return, predicted_direction, 
         model_name, confidence, prediction_type)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ''', (symbol, prediction_date, target_date, predicted_return, predicted_direction,
              model_name, confidence, prediction_type))

        prediction_id = cursor.lastrowid
        conn.commit()
        conn.close()

        return prediction_id

    def update_actual_results(self):
        """Update predictions with actual results"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # Get unverified predictions where target date has passed
        cursor.execute('''
        SELECT id, symbol, prediction_date, target_date, predicted_return, predicted_direction
        FROM predictions 
        WHERE is_verified = 0 AND target_date <= ?
        ''', (datetime.now().date(),))

        unverified = cursor.fetchall()

        for pred_id, symbol, pred_date, target_date, pred_return, pred_direction in unverified:
            try:
                # Get actual price data
                actual_data = self._get_actual_price_data(symbol, pred_date, target_date)

                if actual_data:
                    actual_return = actual_data['return']
                    actual_direction = 1 if actual_return > 0 else 0

                    # Update the prediction with actual results
                    cursor.execute('''
                    UPDATE predictions 
                    SET actual_return = ?, actual_direction = ?, is_verified = 1
                    WHERE id = ?
                    ''', (actual_return, actual_direction, pred_id))

            except Exception as e:
                print(f"Error updating prediction {pred_id}: {e}")

        conn.commit()
        conn.close()

    def _get_actual_price_data(self, symbol, pred_date, target_date):
        """Get actual price data for verification"""
        try:
            import yfinance as yf

            # Get data from prediction date to target date + 1 day buffer
            end_date = target_date + timedelta(days=2)
            ticker = yf.Ticker(symbol)
            data = ticker.history(start=pred_date, end=end_date)

            if len(data) >= 2:
                start_price = data['Close'].iloc[0]

                # Find the closest price to target date
                target_price = None
                for date, row in data.iterrows():
                    if date.date() >= target_date:
                        target_price = row['Close']
                        break

                if target_price is None:
                    target_price = data['Close'].iloc[-1]

                actual_return = (target_price - start_price) / start_price

                return {
                    'return': actual_return,
                    'start_price': start_price,
                    'end_price': target_price
                }

        except Exception as e:
            print(f"Error fetching actual data for {symbol}: {e}")

        return None

    def get_accuracy_metrics(self, days_back=30, model_name=None):
        """Calculate accuracy metrics"""
        conn = sqlite3.connect(self.db_path)

        query = '''
        SELECT * FROM predictions 
        WHERE is_verified = 1 AND prediction_date >= ?
        '''
        params = [datetime.now().date() - timedelta(days=days_back)]

        if model_name:
            query += ' AND model_name = ?'
            params.append(model_name)

        df = pd.read_sql_query(query, conn, params=params)
        conn.close()

        if len(df) == 0:
            return None

        # Calculate metrics
        total_predictions = len(df)

        # Directional accuracy
        correct_direction = sum(df['predicted_direction'] == df['actual_direction'])
        directional_accuracy = correct_direction / total_predictions

        # Return prediction accuracy (within 1% error)
        return_errors = abs(df['predicted_return'] - df['actual_return'])
        accurate_returns = sum(return_errors <= 0.01)  # Within 1%
        return_accuracy = accurate_returns / total_predictions

        # Average return error
        avg_return_error = return_errors.mean()

        # Calculate profit/loss if following predictions
        simulated_returns = []
        for _, row in df.iterrows():
            if row['predicted_direction'] == 1:  # Predicted UP, would have bought
                simulated_returns.append(row['actual_return'])
            else:  # Predicted DOWN, would have sold/avoided
                simulated_returns.append(-row['actual_return'])  # Profit from avoiding loss

        avg_simulated_return = sum(simulated_returns) / len(simulated_returns)

        return {
            'total_predictions': total_predictions,
            'directional_accuracy': directional_accuracy * 100,
            'return_accuracy': return_accuracy * 100,
            'avg_return_error': avg_return_error * 100,
            'avg_simulated_return': avg_simulated_return * 100,
            'period_days': days_back
        }

    def log_daily_activity(self, date=None):
        """Log daily activity statistics"""
        if date is None:
            date = datetime.now().date()

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # Count daily predictions
        cursor.execute('''
        SELECT COUNT(*) as total_predictions,
               COUNT(DISTINCT symbol) as unique_stocks,
               AVG(confidence) as avg_confidence
        FROM predictions 
        WHERE DATE(created_at) = ?
        ''', (date,))

        result = cursor.fetchone()

        if result and result[0] > 0:
            cursor.execute('''
            INSERT OR REPLACE INTO daily_stats 
            (date, total_predictions, unique_stocks, avg_confidence)
            VALUES (?, ?, ?, ?)
            ''', (date, result[0], result[1], result[2] or 0))

        conn.commit()
        conn.close()

    def get_daily_stats(self, days_back=30):
        """Get daily statistics"""
        conn = sqlite3.connect(self.db_path)

        df = pd.read_sql_query('''
        SELECT * FROM daily_stats 
        WHERE date >= ?
        ORDER BY date DESC
        ''', conn, params=[datetime.now().date() - timedelta(days=days_back)])

        conn.close()
        return df

    def log_user_activity(self, user_id, symbol, action):
        """Log user activity"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute('''
        INSERT INTO user_activity (user_id, symbol, action)
        VALUES (?, ?, ?)
        ''', (user_id, symbol, action))

        conn.commit()
        conn.close()

    def get_popular_stocks(self, days_back=7):
        """Get most predicted stocks"""
        conn = sqlite3.connect(self.db_path)

        df = pd.read_sql_query('''
        SELECT symbol, COUNT(*) as prediction_count
        FROM predictions 
        WHERE prediction_date >= ?
        GROUP BY symbol
        ORDER BY prediction_count DESC
        LIMIT 10
        ''', conn, params=[datetime.now().date() - timedelta(days=days_back)])

        conn.close()
        return df