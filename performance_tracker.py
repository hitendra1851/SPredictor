"""
Performance tracking and accuracy monitoring
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from database_manager import DatabaseManager
# Updated import to use the singleton pattern
from cache_manager import get_cache_manager
import plotly.graph_objects as go
import plotly.express as px


class PerformanceTracker:
    def __init__(self):
        self.db = DatabaseManager()
        self.cache = get_cache_manager()

    def track_prediction(self, symbol, predictions, model_name, user_id=None):
        """Track a new prediction"""
        prediction_ids = []

        for pred_type, pred_data in predictions.items():
            if 'return' in pred_type or 'direction' in pred_type:
                # Determine prediction type
                if 'day' in pred_type:
                    prediction_type = 'next_day'
                else:
                    prediction_type = 'next_week'

                # Store prediction
                pred_id = self.db.store_prediction(
                    symbol=symbol,
                    prediction_data=pred_data,
                    model_name=model_name,
                    prediction_type=prediction_type
                )
                prediction_ids.append(pred_id)

        # Log user activity
        if user_id:
            self.db.log_user_activity(user_id, symbol, 'prediction')

        # Update daily stats
        self.db.log_daily_activity()

        return prediction_ids

    def update_all_results(self):
        """Update all pending predictions with actual results"""
        print("🔄 Updating prediction results...")
        self.db.update_actual_results()
        print("✅ Results updated")

    def get_overall_performance(self, days_back=30):
        """Get overall system performance"""
        metrics = self.db.get_accuracy_metrics(days_back=days_back)

        if not metrics:
            return {
                'total_predictions': 0,
                'directional_accuracy': 0,
                'return_accuracy': 0,
                'avg_return_error': 0,
                'avg_simulated_return': 0,
                'status': 'No data available'
            }

        return metrics

    def get_model_performance(self, days_back=30):
        """Get performance by model"""
        model_names = ['random_forest_reg', 'xgboost_reg', 'lightgbm_reg', 'linear_regression']

        model_performance = {}

        for model in model_names:
            metrics = self.db.get_accuracy_metrics(days_back=days_back, model_name=model)
            if metrics:
                model_performance[model] = metrics

        return model_performance

    def get_daily_prediction_stats(self, days_back=30):
        """Get daily prediction statistics"""
        return self.db.get_daily_stats(days_back=days_back)

    def get_popular_stocks(self, days_back=7):
        """Get most predicted stocks"""
        return self.db.get_popular_stocks(days_back=days_back)

    def calculate_portfolio_performance(self, predictions_df):
        """Calculate hypothetical portfolio performance"""
        if len(predictions_df) == 0:
            return None

        # Simulate trading based on predictions
        initial_capital = 100000  # ₹1 Lakh
        current_capital = initial_capital
        trades = []

        for _, row in predictions_df.iterrows():
            if row['is_verified']:
                # Simulate trade execution
                if row['predicted_direction'] == 1:  # Buy signal
                    # Calculate return if we bought
                    trade_return = row['actual_return']
                    current_capital *= (1 + trade_return)

                    trades.append({
                        'date': row['prediction_date'],
                        'symbol': row['symbol'],
                        'action': 'BUY',
                        'return': trade_return,
                        'capital': current_capital
                    })

        total_return = (current_capital - initial_capital) / initial_capital * 100

        return {
            'initial_capital': initial_capital,
            'final_capital': current_capital,
            'total_return': total_return,
            'total_trades': len(trades),
            'trades': trades
        }

    def create_performance_charts(self, days_back=30):
        """Create performance visualization charts"""

        # Get daily stats
        daily_stats = self.get_daily_prediction_stats(days_back)

        charts = {}

        if len(daily_stats) > 0:
            # Daily predictions chart
            fig_daily = go.Figure()
            fig_daily.add_trace(go.Scatter(
                x=daily_stats['date'],
                y=daily_stats['total_predictions'],
                mode='lines+markers',
                name='Daily Predictions',
                line=dict(color='#1f77b4', width=3)
            ))
            fig_daily.update_layout(
                title='📊 Daily Prediction Volume',
                xaxis_title='Date',
                yaxis_title='Number of Predictions',
                height=400
            )
            charts['daily_predictions'] = fig_daily

        # Model performance comparison
        model_perf = self.get_model_performance(days_back)

        if model_perf:
            models = list(model_perf.keys())
            accuracies = [model_perf[model]['directional_accuracy'] for model in models]

            fig_models = go.Figure()
            fig_models.add_trace(go.Bar(
                x=[m.replace('_', ' ').title() for m in models],
                y=accuracies,
                marker_color=['#ff7f0e', '#2ca02c', '#d62728', '#9467bd'][:len(models)]
            ))
            fig_models.update_layout(
                title='🤖 Model Performance Comparison',
                xaxis_title='AI Model',
                yaxis_title='Directional Accuracy (%)',
                height=400
            )
            charts['model_performance'] = fig_models

        # Popular stocks
        popular = self.get_popular_stocks(days_back)

        if len(popular) > 0:
            fig_popular = go.Figure()
            fig_popular.add_trace(go.Bar(
                x=popular['symbol'].str.replace('.NS', ''),
                y=popular['prediction_count'],
                marker_color='#17becf'
            ))
            fig_popular.update_layout(
                title='🔥 Most Predicted Stocks',
                xaxis_title='Stock Symbol',
                yaxis_title='Prediction Count',
                height=400
            )
            charts['popular_stocks'] = fig_popular

        return charts

    def generate_performance_report(self, days_back=30):
        """Generate comprehensive performance report"""

        overall_perf = self.get_overall_performance(days_back)
        model_perf = self.get_model_performance(days_back)
        daily_stats = self.get_daily_prediction_stats(days_back)
        popular_stocks = self.get_popular_stocks(days_back)

        report = {
            'generated_at': datetime.now(),
            'period_days': days_back,
            'overall_performance': overall_perf,
            'model_performance': model_perf,
            'daily_statistics': {
                'total_days': len(daily_stats),
                'avg_daily_predictions': daily_stats['total_predictions'].mean() if len(daily_stats) > 0 else 0,
                'total_predictions': daily_stats['total_predictions'].sum() if len(daily_stats) > 0 else 0,
                'unique_stocks': daily_stats['unique_stocks'].sum() if len(daily_stats) > 0 else 0
            },
            'popular_stocks': popular_stocks.to_dict('records') if len(popular_stocks) > 0 else [],
            'summary': {
                'status': 'healthy' if overall_perf['directional_accuracy'] > 55 else 'needs_improvement',
                'best_model': max(model_perf.keys(),
                                  key=lambda x: model_perf[x]['directional_accuracy']) if model_perf else 'unknown',
                'recommendations': []
            }
        }

        # Add recommendations
        if overall_perf['directional_accuracy'] < 50:
            report['summary']['recommendations'].append("Consider retraining models with more recent data")

        if overall_perf['avg_return_error'] > 5:
            report['summary']['recommendations'].append("Review return prediction algorithms")

        if len(daily_stats) > 0 and daily_stats['total_predictions'].std() > daily_stats['total_predictions'].mean():
            report['summary']['recommendations'].append(
                "Prediction volume is highly variable - consider load balancing")

        return report