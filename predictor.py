"""
Live Stock Price Prediction Engine
"""
import pandas as pd
import numpy as np
import joblib
import os
from datetime import datetime, timedelta
import warnings

warnings.filterwarnings('ignore')

from data_fetcher import StockDataFetcher
from technical_indicators import TechnicalIndicators
from config import OUTPUT_DIR


class StockPredictor:
    def __init__(self):
        self.models = {}
        self.model_performance = {}
        self.scaler = None
        self.features = None

    def load_best_models(self, symbol):
        """Load the best performing models for each prediction type"""
        print(f"📂 Loading best models for {symbol}...")

        symbol_clean = symbol.replace('.NS', '').replace('.BO', '').lower()

        # Define prediction types and their corresponding models
        prediction_types = {
            'next_day_return': ['linear_regression', 'ridge_regression', 'lasso_regression',
                                'random_forest_reg', 'xgboost_reg', 'lightgbm_reg'],
            'next_day_direction': ['random_forest_cls', 'xgboost_cls', 'lightgbm_cls'],
            'next_week_return': ['linear_regression', 'ridge_regression', 'lasso_regression',
                                 'random_forest_reg', 'xgboost_reg', 'lightgbm_reg'],
            'next_week_direction': ['random_forest_cls', 'xgboost_cls', 'lightgbm_cls']
        }

        loaded_models = {}

        for pred_type, model_list in prediction_types.items():
            best_model = None
            best_model_name = None

            # Try to load each model and find the best one
            for model_name in model_list:
                model_path = os.path.join(OUTPUT_DIR, f"{symbol_clean}_{pred_type}_{model_name}_model.joblib")
                features_path = os.path.join(OUTPUT_DIR, f"{symbol_clean}_{pred_type}_{model_name}_features.joblib")

                if os.path.exists(model_path) and os.path.exists(features_path):
                    try:
                        model = joblib.load(model_path)
                        features = joblib.load(features_path)

                        loaded_models[f"{pred_type}_{model_name}"] = {
                            'model': model,
                            'features': features,
                            'type': pred_type,
                            'name': model_name
                        }

                        # For now, use the first available model as best
                        # In production, you'd load performance metrics to determine the actual best
                        if best_model is None:
                            best_model = model
                            best_model_name = model_name

                    except Exception as e:
                        print(f"  ⚠️ Error loading {model_name}: {e}")

            if best_model:
                loaded_models[f"best_{pred_type}"] = loaded_models[f"{pred_type}_{best_model_name}"]

        self.models = loaded_models
        print(f"✅ Loaded {len(loaded_models)} models")
        return loaded_models

    def get_latest_data(self, symbol, days=100):
        """Get latest stock data for prediction"""
        print(f"📊 Fetching latest data for {symbol}...")

        fetcher = StockDataFetcher()
        data = fetcher.fetch_stock_data(symbol, period="6mo")  # Get 6 months of data

        if data is None:
            print("❌ Failed to fetch data")
            return None

        # Add technical indicators
        indicator_calc = TechnicalIndicators()
        enhanced_data = indicator_calc.add_all_indicators(data)

        # Clean data
        clean_data = enhanced_data.fillna(method='ffill').fillna(method='bfill')
        clean_data = clean_data.replace([np.inf, -np.inf], np.nan).fillna(0)

        print(f"✅ Got {len(clean_data)} days of data")
        return clean_data

    def make_predictions(self, symbol):
        """Make predictions using all loaded models"""
        print(f"🔮 Making predictions for {symbol}...")

        # Get latest data
        data = self.get_latest_data(symbol)
        if data is None:
            return None

        # Get the most recent data point for prediction
        latest_data = data.iloc[-1:]

        predictions = {}

        # Make predictions with each model
        for model_key, model_data in self.models.items():
            if 'best_' not in model_key:  # Skip the best model references
                continue

            try:
                model = model_data['model']
                required_features = model_data['features']
                pred_type = model_data['type']
                model_name = model_data['name']

                # Prepare features for this model
                available_features = [f for f in required_features if f in latest_data.columns]

                if len(available_features) == 0:
                    print(f"  ⚠️ No features available for {model_key}")
                    continue

                X_pred = latest_data[available_features].copy()

                # Handle different model types
                if any(sklearn_name in model_name.lower() for sklearn_name in
                       ['linear', 'ridge', 'lasso', 'random_forest']):
                    X_final = X_pred.values
                else:
                    X_final = X_pred.copy()
                    X_final.columns = [str(col) for col in X_final.columns]

                # Make prediction
                pred = model.predict(X_final)[0]

                # Get confidence/probability if available
                confidence = None
                if hasattr(model, 'predict_proba'):
                    try:
                        proba = model.predict_proba(X_final)[0]
                        confidence = max(proba)
                    except:
                        confidence = None
                elif hasattr(model, 'decision_function'):
                    try:
                        decision = abs(model.decision_function(X_final)[0])
                        confidence = min(decision, 1.0)  # Cap at 1.0
                    except:
                        confidence = None

                predictions[pred_type] = {
                    'prediction': pred,
                    'confidence': confidence,
                    'model': model_name,
                    'timestamp': datetime.now()
                }

                print(f"  ✅ {pred_type}: {pred:.4f} (model: {model_name})")

            except Exception as e:
                print(f"  ❌ Error with {model_key}: {e}")

        return predictions

    def generate_trading_recommendation(self, predictions, current_price):
        """Generate trading recommendations based on predictions"""
        recommendations = {
            'action': 'HOLD',
            'confidence': 'LOW',
            'reasoning': [],
            'price_target': None,
            'risk_level': 'MEDIUM'
        }

        if not predictions:
            recommendations['reasoning'].append("No predictions available")
            return recommendations

        # Analyze predictions
        signals = []

        # Next day return prediction
        if 'next_day_return' in predictions:
            return_pred = predictions['next_day_return']['prediction']
            if return_pred > 0.02:  # > 2% predicted return
                signals.append(('BUY', 'strong', f"Predicted +{return_pred * 100:.1f}% return tomorrow"))
                recommendations['price_target'] = current_price * (1 + return_pred)
            elif return_pred > 0.005:  # > 0.5% predicted return
                signals.append(('BUY', 'weak', f"Predicted +{return_pred * 100:.1f}% return tomorrow"))
                recommendations['price_target'] = current_price * (1 + return_pred)
            elif return_pred < -0.02:  # < -2% predicted return
                signals.append(('SELL', 'strong', f"Predicted {return_pred * 100:.1f}% return tomorrow"))
            elif return_pred < -0.005:  # < -0.5% predicted return
                signals.append(('SELL', 'weak', f"Predicted {return_pred * 100:.1f}% return tomorrow"))

        # Next day direction prediction
        if 'next_day_direction' in predictions:
            direction_pred = predictions['next_day_direction']['prediction']
            confidence = predictions['next_day_direction']['confidence'] or 0.5

            if direction_pred == 1 and confidence > 0.6:
                signals.append(('BUY', 'medium', f"Predicted UP direction ({confidence * 100:.0f}% confidence)"))
            elif direction_pred == 0 and confidence > 0.6:
                signals.append(('SELL', 'medium', f"Predicted DOWN direction ({confidence * 100:.0f}% confidence)"))

        # Next week predictions (longer term view)
        if 'next_week_return' in predictions:
            week_return_pred = predictions['next_week_return']['prediction']
            if week_return_pred > 0.05:  # > 5% weekly return
                signals.append(('BUY', 'medium', f"Predicted +{week_return_pred * 100:.1f}% weekly return"))
            elif week_return_pred < -0.05:  # < -5% weekly return
                signals.append(('SELL', 'medium', f"Predicted {week_return_pred * 100:.1f}% weekly return"))

        # Combine signals
        buy_signals = [s for s in signals if s[0] == 'BUY']
        sell_signals = [s for s in signals if s[0] == 'SELL']

        # Determine final recommendation
        if len(buy_signals) > len(sell_signals):
            recommendations['action'] = 'BUY'
            strong_buys = len([s for s in buy_signals if s[1] == 'strong'])
            if strong_buys > 0:
                recommendations['confidence'] = 'HIGH'
                recommendations['risk_level'] = 'MEDIUM'
            else:
                recommendations['confidence'] = 'MEDIUM'
                recommendations['risk_level'] = 'MEDIUM'

        elif len(sell_signals) > len(buy_signals):
            recommendations['action'] = 'SELL'
            strong_sells = len([s for s in sell_signals if s[1] == 'strong'])
            if strong_sells > 0:
                recommendations['confidence'] = 'HIGH'
                recommendations['risk_level'] = 'HIGH'
            else:
                recommendations['confidence'] = 'MEDIUM'
                recommendations['risk_level'] = 'MEDIUM'
        else:
            recommendations['action'] = 'HOLD'
            recommendations['confidence'] = 'LOW'
            recommendations['risk_level'] = 'LOW'

        # Add reasoning
        for signal in signals:
            recommendations['reasoning'].append(signal[2])

        if not recommendations['reasoning']:
            recommendations['reasoning'].append("All predictions suggest minimal price movement")

        return recommendations

    def get_model_performance_summary(self, symbol):
        """Get performance summary of all models (if available)"""
        # This would ideally load saved backtest results
        # For now, we'll return a simple summary

        summary = {
            'best_model_return': 'Random Forest',
            'best_model_direction': 'XGBoost',
            'last_updated': datetime.now().strftime('%Y-%m-%d %H:%M'),
            'models_available': len(self.models)
        }

        return summary


def validate_prediction(self, prediction_value, prediction_type):
    """Validate if prediction is within reasonable bounds"""
    if prediction_value is None:
        return False

    # Set reasonable bounds
    if 'day' in prediction_type.lower():
        max_change = 0.20  # 20% max daily change
    else:
        max_change = 0.50  # 50% max weekly change

    return abs(prediction_value) <= max_change
def predict_stock_live(symbol):
    """Main function to predict stock and provide recommendation"""
    print(f"🚀 LIVE STOCK PREDICTION FOR {symbol}")
    print("=" * 50)

    predictor = StockPredictor()

    # Load models
    models = predictor.load_best_models(symbol)
    if not models:
        print("❌ No trained models found. Please train models first.")
        return None

    # Make predictions
    predictions = predictor.make_predictions(symbol)
    if not predictions:
        print("❌ Failed to make predictions")
        return None

    # Get current price
    fetcher = StockDataFetcher()
    current_data = fetcher.fetch_stock_data(symbol, period="5d")
    current_price = current_data['Close'].iloc[-1] if current_data is not None else 0

    # Generate recommendation
    recommendation = predictor.generate_trading_recommendation(predictions, current_price)

    # Display results
    print(f"\n💰 CURRENT PRICE: ₹{current_price:.2f}")
    print(f"🤖 AI RECOMMENDATION: {recommendation['action']}")
    print(f"🎯 CONFIDENCE: {recommendation['confidence']}")
    print(f"⚠️ RISK LEVEL: {recommendation['risk_level']}")

    if recommendation['price_target']:
        print(f"🎯 PRICE TARGET: ₹{recommendation['price_target']:.2f}")

    print(f"\n💡 REASONING:")
    for reason in recommendation['reasoning']:
        print(f"  • {reason}")

    print(f"\n📊 DETAILED PREDICTIONS:")
    for pred_type, pred_data in predictions.items():
        if 'return' in pred_type:
            print(f"  {pred_type}: {pred_data['prediction'] * 100:+.2f}% (model: {pred_data['model']})")
        else:
            direction = "UP ⬆️" if pred_data['prediction'] == 1 else "DOWN ⬇️"
            conf = pred_data['confidence'] or 0.5
            print(f"  {pred_type}: {direction} ({conf * 100:.0f}% confidence, model: {pred_data['model']})")

    return {
        'predictions': predictions,
        'recommendation': recommendation,
        'current_price': current_price
    }


if __name__ == "__main__":
    # Test with RELIANCE
    result = predict_stock_live("RELIANCE.NS")