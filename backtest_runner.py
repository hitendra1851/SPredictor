"""
Backtest Runner - Integrates ML models with backtesting system
"""
import pandas as pd
import numpy as np
import joblib
import os
from datetime import datetime
import warnings

warnings.filterwarnings('ignore')

# Import our modules
from backtester import TradingStrategy, Backtester
from backtest_visualizer import BacktestVisualizer
from data_fetcher import StockDataFetcher
from config import OUTPUT_DIR


class MLBacktestRunner:
    def __init__(self):
        self.models = {}
        self.model_features = {}
        self.backtest_results = {}
        self.symbol = None

    def load_trained_models(self, symbol, target_type='next_day_return'):
        """Load all trained models for a specific target type"""
        print(f"📂 Loading trained models for {symbol} - {target_type}")

        symbol_clean = symbol.replace('.NS', '').replace('.BO', '').lower()
        model_types = ['linear_regression', 'ridge_regression', 'lasso_regression',
                       'random_forest_reg', 'xgboost_reg', 'lightgbm_reg']

        loaded_models = {}

        for model_name in model_types:
            model_path = os.path.join(OUTPUT_DIR, f"{symbol_clean}_{target_type}_{model_name}_model.joblib")
            features_path = os.path.join(OUTPUT_DIR, f"{symbol_clean}_{target_type}_{model_name}_features.joblib")

            try:
                if os.path.exists(model_path) and os.path.exists(features_path):
                    model = joblib.load(model_path)
                    features = joblib.load(features_path)
                    loaded_models[model_name] = {
                        'model': model,
                        'features': features
                    }
                    print(f"  ✅ Loaded {model_name}")
                else:
                    print(f"  ⚠️ Files not found for {model_name}")

            except Exception as e:
                print(f"  ❌ Error loading {model_name}: {e}")

        self.models = loaded_models
        self.symbol = symbol
        print(f"📊 Successfully loaded {len(loaded_models)} models")
        return loaded_models

    def prepare_test_data(self, symbol, period="2y"):
        """Fetch and prepare fresh test data"""
        print(f"📊 Preparing test data for {symbol}...")

        # Fetch fresh data
        fetcher = StockDataFetcher()
        data = fetcher.fetch_stock_data(symbol, period=period)

        if data is None:
            print("❌ Failed to fetch data")
            return None, None

        # Load the common features (from our dataset preparation)
        symbol_clean = symbol.replace('.NS', '').replace('.BO', '').lower()
        features_path = os.path.join(OUTPUT_DIR, f"{symbol_clean}_common_features.joblib")
        scaler_path = os.path.join(OUTPUT_DIR, f"{symbol_clean}_common_scaler.joblib")

        try:
            common_features = joblib.load(features_path)
            scaler = joblib.load(scaler_path)
            print(f"✅ Loaded common features: {len(common_features)} features")
        except:
            print("⚠️ Using first model's features as fallback")
            if self.models:
                first_model = list(self.models.values())[0]
                common_features = first_model['features']
                scaler = None
            else:
                print("❌ No models loaded")
                return None, None

        # Add technical indicators (simplified version)
        from technical_indicators import TechnicalIndicators
        indicator_calc = TechnicalIndicators()
        enhanced_data = indicator_calc.add_all_indicators(data)

        # Clean data
        clean_data = enhanced_data.fillna(method='ffill').fillna(method='bfill')
        clean_data = clean_data.replace([np.inf, -np.inf], np.nan).fillna(0)

        # Extract available features
        available_features = [f for f in common_features if f in clean_data.columns]
        if len(available_features) != len(common_features):
            missing = [f for f in common_features if f not in clean_data.columns]
            print(f"⚠️ Missing {len(missing)} features: {missing[:5]}...")

        # Create feature matrix
        X = clean_data[available_features].copy()

        # Scale if scaler available
        if scaler is not None:
            try:
                X_scaled = pd.DataFrame(
                    scaler.transform(X),
                    columns=X.columns,
                    index=X.index
                )
                X = X_scaled
                print("✅ Applied scaling")
            except Exception as e:
                print(f"⚠️ Scaling failed: {e}, using unscaled data")

        print(f"📊 Prepared data shape: {X.shape}")
        return clean_data, X

    def generate_model_predictions(self, X_features):
        """Generate predictions from all loaded models"""
        print("🔮 Generating predictions from all models...")

        predictions = {}

        for model_name, model_data in self.models.items():
            try:
                model = model_data['model']
                required_features = model_data['features']

                # Get available features for this model
                available_features = [f for f in required_features if f in X_features.columns]

                if len(available_features) == 0:
                    print(f"  ❌ No features available for {model_name}")
                    continue

                # Prepare data for this specific model
                X_model = X_features[available_features].copy()

                # Handle different model types
                if any(sklearn_name in model_name.lower() for sklearn_name in
                       ['linear', 'ridge', 'lasso', 'random_forest']):
                    # Convert to numpy for sklearn models
                    X_pred = X_model.values
                else:
                    # Keep as DataFrame for XGBoost/LightGBM with string columns
                    X_pred = X_model.copy()
                    X_pred.columns = [str(col) for col in X_pred.columns]

                # Generate predictions
                pred = model.predict(X_pred)
                predictions[model_name] = pd.Series(pred, index=X_features.index, name='predicted')

                print(f"  ✅ {model_name}: {len(pred)} predictions")

            except Exception as e:
                print(f"  ❌ Error with {model_name}: {e}")

        print(f"📊 Generated predictions from {len(predictions)} models")
        return predictions

    def run_model_backtests(self, price_data, predictions_dict,
                            strategies=['threshold', 'quantile'],
                            initial_capital=100000):
        """Run backtests for all models and strategies"""
        print(f"\n🚀 RUNNING BACKTESTS")
        print("=" * 60)

        all_results = {}

        for model_name, predictions in predictions_dict.items():
            print(f"\n📊 Backtesting {model_name}...")

            model_results = {}

            for strategy_name in strategies:
                try:
                    # Create trading strategy
                    trading_strategy = TradingStrategy(
                        initial_capital=initial_capital,
                        commission_rate=0.001,  # 0.1% brokerage
                        slippage_rate=0.0005,  # 0.05% slippage
                        position_size=0.2  # 20% position size
                    )

                    # Create backtester
                    backtester = Backtester(strategy=trading_strategy)

                    # Prepare predictions DataFrame
                    pred_df = pd.DataFrame({
                        'predicted': predictions,
                        'actual': price_data['Close'].pct_change().shift(-1)  # Next day actual return
                    }).dropna()

                    # Run backtest
                    results = backtester.run_backtest(
                        data=price_data,
                        predictions=pred_df,
                        symbol=self.symbol,
                        signal_method=strategy_name
                    )

                    if results:
                        strategy_key = f"{model_name}_{strategy_name}"
                        model_results[strategy_key] = {
                            'backtester': backtester,
                            'results': results
                        }
                        print(f"  ✅ {strategy_name} strategy: {results['total_return']:+.1f}% return")

                except Exception as e:
                    print(f"  ❌ Error with {model_name} - {strategy_name}: {e}")

            all_results[model_name] = model_results

        self.backtest_results = all_results
        return all_results

    def print_comprehensive_results(self):
        """Print user-friendly results for all models and strategies"""
        print(f"\n" + "=" * 80)
        print(f"📊 YOUR TRADING STRATEGY RESULTS")
        print(f"=" * 80)

        if not self.backtest_results:
            print("❌ No trading results available. Please run the backtest first.")
            return

        # Collect all results
        all_strategies = []

        for model_name, strategies in self.backtest_results.items():
            for strategy_key, strategy_data in strategies.items():
                results = strategy_data['results']
                strategy_name = strategy_key.split('_')[-1]

                # Make model names more readable
                readable_model = model_name.replace('_', ' ').title()
                readable_model = readable_model.replace('Reg', '').replace('Cls', '').strip()

                all_strategies.append({
                    'model': readable_model,
                    'strategy': strategy_name.title(),
                    'total_return': results['total_return'],
                    'annual_return': results['annual_return'],
                    'sharpe_ratio': results['sharpe_ratio'],
                    'max_drawdown': results['max_drawdown'],
                    'win_rate': results['win_rate'],
                    'total_trades': results['total_trades'],
                    'final_value': results['final_portfolio_value'],
                    'total_costs': results['total_costs'],
                    'benchmark_return': results['benchmark_return'],
                    'outperformance': results['outperformance']
                })

        if not all_strategies:
            print("❌ No strategy results to display")
            return

        # Sort by total return
        all_strategies.sort(key=lambda x: x['total_return'], reverse=True)

        # Display summary
        best_strategy = all_strategies[0]
        worst_strategy = all_strategies[-1]

        print(f"\n🎯 QUICK SUMMARY")
        print(f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
        print(f"💼 Starting Investment: {self.format_currency(100000)}")
        print(f"📈 Best Strategy: {best_strategy['model']} ({best_strategy['strategy']})")
        print(f"💰 Best Final Value: {self.format_currency(best_strategy['final_value'])}")
        print(
            f"📊 Best Return: {best_strategy['total_return']:+.1f}% vs Market: {best_strategy['benchmark_return']:+.1f}%")

        grade, grade_desc = self.get_performance_grade(best_strategy['total_return'])
        print(f"🏆 Performance Grade: {grade} - {grade_desc}")

        print(f"\n📋 DETAILED RESULTS")
        print(f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")

        for i, strategy in enumerate(all_strategies, 1):
            print(f"\n#{i}. {strategy['model']} - {strategy['strategy']} Strategy")
            print(f"    💰 Final Portfolio Value: {self.format_currency(strategy['final_value'])}")
            print(f"    📈 Total Profit/Loss: {strategy['total_return']:+.1f}%")

            if strategy['outperformance'] > 0:
                print(f"    🎯 Beat the market by: +{strategy['outperformance']:.1f}%")
            else:
                print(f"    📉 Underperformed market by: {strategy['outperformance']:.1f}%")

            print(f"    🎲 Winning trades: {strategy['win_rate']:.0f}% ({strategy['total_trades']} total trades)")
            print(f"    💸 Trading costs: {self.format_currency(strategy['total_costs'])}")

            # Risk assessment
            if abs(strategy['max_drawdown']) < 5:
                risk_level = "🟢 LOW RISK"
            elif abs(strategy['max_drawdown']) < 15:
                risk_level = "🟡 MEDIUM RISK"
            else:
                risk_level = "🔴 HIGH RISK"

            print(f"    ⚠️ Risk Level: {risk_level} (Max loss: {strategy['max_drawdown']:.1f}%)")

        # Provide recommendations
        print(f"\n💡 RECOMMENDATIONS")
        print(f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")

        profitable_strategies = [s for s in all_strategies if s['total_return'] > 0]

        if profitable_strategies:
            best = profitable_strategies[0]
            print(f"✅ RECOMMENDED STRATEGY: {best['model']} - {best['strategy']}")
            print(f"   Why: Best overall returns with {best['total_return']:+.1f}% profit")
            print(f"   Your ₹1L would become: {self.format_currency(best['final_value'])}")

            if best['outperformance'] > 5:
                print(f"   🎯 Significantly beats buy-and-hold by {best['outperformance']:+.1f}%")
            elif best['outperformance'] > 0:
                print(f"   👍 Slightly beats buy-and-hold by {best['outperformance']:+.1f}%")
            else:
                print(f"   ⚠️ Consider buy-and-hold instead (simpler, {abs(best['outperformance']):.1f}% better)")
        else:
            print(f"❌ NO PROFITABLE STRATEGIES FOUND")
            print(f"   All strategies lost money. Consider:")
            print(f"   • Adjusting model parameters")
            print(f"   • Using different time periods")
            print(f"   • Simple buy-and-hold might be better")

        # Risk warnings
        print(f"\n⚠️ IMPORTANT NOTES")
        print(f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
        print(f"• These are historical results - future performance may differ")
        print(f"• Real trading involves additional risks and costs")
        print(f"• Always invest only what you can afford to lose")
        print(f"• Consider consulting a financial advisor")

        return all_strategies

    def format_currency(self, amount):
        """Format currency in Indian style"""
        if amount >= 10000000:  # 1 crore
            return f"₹{amount / 10000000:.1f} Cr"
        elif amount >= 100000:  # 1 lakh
            return f"₹{amount / 100000:.1f} L"
        else:
            return f"₹{amount:,.0f}"

    def get_performance_grade(self, return_pct):
        """Get performance grade based on returns"""
        if return_pct >= 20:
            return "🏆 EXCELLENT", "Outstanding performance!"
        elif return_pct >= 10:
            return "✅ VERY GOOD", "Great returns!"
        elif return_pct >= 5:
            return "👍 GOOD", "Solid performance"
        elif return_pct >= 0:
            return "😐 AVERAGE", "Modest gains"
        elif return_pct >= -10:
            return "⚠️ POOR", "Some losses"
        else:
            return "❌ VERY POOR", "Significant losses"

    def explain_metric(self, metric_name, value):
        """Provide user-friendly explanations for metrics"""
        explanations = {
            'sharpe_ratio': {
                'desc': 'Risk-Adjusted Returns',
                'good_threshold': 1.0,
                'explanation': 'Higher is better. Above 1.0 is good, above 2.0 is excellent.'
            },
            'max_drawdown': {
                'desc': 'Worst Loss Period',
                'good_threshold': -10,
                'explanation': 'Lower (closer to 0) is better. Shows biggest temporary loss.'
            },
            'win_rate': {
                'desc': 'Winning Trades',
                'good_threshold': 50,
                'explanation': 'Percentage of profitable trades. Above 50% is good.'
            }
        }

        if metric_name in explanations:
            info = explanations[metric_name]
            return info['desc'], info['explanation']
        return metric_name, "Financial metric"

    def print_simple_summary(self):
        """Print a very simple, easy-to-understand summary"""
        print(f"\n" + "🎯" * 25)
        print(f"SIMPLE SUMMARY - DID YOUR AI MAKE MONEY?")
        print(f"🎯" * 25)

        if not self.backtest_results:
            print("❌ No results available")
            return

        # Find best strategy
        best_return = -float('inf')
        best_info = None

        for model_name, strategies in self.backtest_results.items():
            for strategy_key, strategy_data in strategies.items():
                if strategy_data['results']['total_return'] > best_return:
                    best_return = strategy_data['results']['total_return']
                    best_info = {
                        'model': model_name.replace('_', ' ').title(),
                        'return': strategy_data['results']['total_return'],
                        'final_value': strategy_data['results']['final_portfolio_value'],
                        'trades': strategy_data['results']['total_trades'],
                        'win_rate': strategy_data['results']['win_rate'],
                        'vs_market': strategy_data['results']['outperformance']
                    }

        if best_info:
            print(f"\n💼 You started with: ₹1,00,000")
            print(f"🤖 Best AI strategy: {best_info['model']}")
            print(f"💰 You would have: {self.format_currency(best_info['final_value'])}")

            if best_info['return'] > 0:
                print(
                    f"🎉 PROFIT: +{best_info['return']:.1f}% ({self.format_currency(best_info['final_value'] - 100000)} gained)")
            else:
                print(
                    f"😞 LOSS: {best_info['return']:.1f}% ({self.format_currency(abs(best_info['final_value'] - 100000))} lost)")

            print(f"📊 Made {best_info['trades']} trades, {best_info['win_rate']:.0f}% were profitable")

            if best_info['vs_market'] > 0:
                print(f"🏆 Beat simple buy-and-hold by {best_info['vs_market']:+.1f}%")
            else:
                print(f"📉 Simple buy-and-hold was {abs(best_info['vs_market']):.1f}% better")

            # Simple recommendation
            if best_info['return'] > 10 and best_info['vs_market'] > 2:
                print(f"\n✅ VERDICT: Your AI trading strategy looks promising!")
            elif best_info['return'] > 0:
                print(f"\n👍 VERDICT: Decent performance, but room for improvement")
            else:
                print(f"\n❌ VERDICT: Strategy needs work - lost money")

        print(f"\n" + "🎯" * 25)

    def create_visualizations(self, price_data):
        """Create all visualizations"""
        print(f"\n📊 Creating visualizations...")

        visualizer = BacktestVisualizer()

        # Plot best performing strategy
        if self.backtest_results:
            # Find best strategy
            best_model = None
            best_strategy = None
            best_return = -float('inf')

            for model_name, strategies in self.backtest_results.items():
                for strategy_key, strategy_data in strategies.items():
                    if strategy_data['results']['total_return'] > best_return:
                        best_return = strategy_data['results']['total_return']
                        best_model = model_name
                        best_strategy = strategy_data['backtester']

            if best_strategy:
                print(f"📈 Plotting best strategy: {best_model}")
                visualizer.plot_equity_curve(best_strategy, price_data, self.symbol)
                visualizer.plot_trade_analysis(best_strategy, self.symbol)

            # Create comparison of all strategies
            all_results = {}
            for model_name, strategies in self.backtest_results.items():
                for strategy_key, strategy_data in strategies.items():
                    all_results[strategy_key] = strategy_data['results']

            if len(all_results) > 1:
                visualizer.plot_performance_comparison(all_results, "ML Model Strategy Comparison")


def run_complete_backtest(symbol="RELIANCE.NS", target_type='next_day_return'):
    """Run complete backtesting pipeline with user-friendly output"""

    print(f"\n🚀 TESTING YOUR AI TRADING STRATEGY")
    print(f"Stock: {symbol.replace('.NS', '')}")
    print(f"Starting Capital: ₹1,00,000")
    print("=" * 60)

    runner = MLBacktestRunner()

    # Step 1: Load models
    print(f"🤖 Loading your trained AI models...")
    models = runner.load_trained_models(symbol, target_type)
    if not models:
        print("❌ Oops! No trained models found. Please train your models first.")
        return None

    print(f"✅ Found {len(models)} AI models ready to trade!")

    # Step 2: Get market data
    print(f"\n📊 Getting latest market data...")
    price_data, X_features = runner.prepare_test_data(symbol, period="1y")
    if price_data is None:
        print("❌ Couldn't get market data. Please check your internet connection.")
        return None

    print(f"✅ Got {len(price_data)} days of market data")

    # Step 3: AI predictions
    print(f"\n🔮 Your AI is analyzing the market...")
    predictions = runner.generate_model_predictions(X_features)
    if not predictions:
        print("❌ AI couldn't make predictions. Something went wrong.")
        return None

    print(f"✅ AI made predictions for {len(predictions)} different models")

    # Step 4: Simulate trading
    print(f"\n💰 Simulating real trading (with costs and fees)...")
    backtest_results = runner.run_model_backtests(
        price_data,
        predictions,
        strategies=['threshold', 'quantile'],
        initial_capital=100000
    )

    if not backtest_results:
        print("❌ Trading simulation failed")
        return None

    print(f"✅ Trading simulation complete!")

    # Step 5: Show results
    print(f"\n📈 Creating your performance report...")

    # Simple summary first
    runner.print_simple_summary()

    # Detailed results
    strategies = runner.print_comprehensive_results()

    # Create charts
    print(f"\n📊 Generating performance charts...")
    runner.create_visualizations(price_data)

    print(f"\n🎉 ANALYSIS COMPLETE!")
    print(f"📁 Check the 'output' folder for detailed charts")
    print(f"💡 Charts show exactly how your money would have grown!")

    return runner, strategies


# Main execution
if __name__ == "__main__":
    # Run backtest for RELIANCE
    runner, results = run_complete_backtest("RELIANCE.NS", "next_day_return")

    if results is not None:
        print(f"\n🎉 Backtesting completed successfully!")
        print(f"📊 Results saved to output folder")
    else:
        print(f"\n❌ Backtesting failed. Check error messages above.")