"""
Backtesting and Trading Strategy Engine
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings

warnings.filterwarnings('ignore')


class TradingStrategy:
    def __init__(self,
                 initial_capital=100000,  # ₹1 Lakh starting capital
                 commission_rate=0.001,  # 0.1% brokerage + taxes
                 slippage_rate=0.0005,  # 0.05% slippage
                 position_size=0.1):  # 10% of portfolio per trade

        self.initial_capital = initial_capital
        self.commission_rate = commission_rate
        self.slippage_rate = slippage_rate
        self.position_size = position_size

        # Portfolio tracking
        self.cash = initial_capital
        self.positions = {}  # {symbol: shares}
        self.portfolio_value = []
        self.trades = []
        self.equity_curve = []
        self.dates = []

    def calculate_position_size(self, price, portfolio_value):
        """Calculate number of shares to buy based on position sizing"""
        target_value = portfolio_value * self.position_size
        shares = int(target_value / price)
        return max(shares, 0)

    def calculate_transaction_cost(self, price, shares):
        """Calculate realistic transaction costs (brokerage + taxes)"""
        trade_value = price * shares
        brokerage = max(trade_value * self.commission_rate, 20)  # Min ₹20 brokerage
        stt = trade_value * 0.001  # Securities Transaction Tax
        exchange_charges = trade_value * 0.0000345
        gst = (brokerage + exchange_charges) * 0.18
        total_cost = brokerage + stt + exchange_charges + gst
        return total_cost

    def execute_trade(self, symbol, signal, price, date, confidence=None):
        """
        Execute a trade based on signal
        signal: 1 (buy), -1 (sell), 0 (hold)
        """
        current_portfolio_value = self.get_portfolio_value(price)
        current_position = self.positions.get(symbol, 0)

        if signal == 1 and current_position == 0:  # Buy signal and no position
            shares = self.calculate_position_size(price, current_portfolio_value)
            if shares > 0:
                # Apply slippage (buy at slightly higher price)
                execution_price = price * (1 + self.slippage_rate)
                trade_value = execution_price * shares
                transaction_cost = self.calculate_transaction_cost(execution_price, shares)
                total_cost = trade_value + transaction_cost

                if self.cash >= total_cost:
                    # Execute buy
                    self.cash -= total_cost
                    self.positions[symbol] = shares

                    # Record trade
                    self.trades.append({
                        'date': date,
                        'symbol': symbol,
                        'action': 'BUY',
                        'shares': shares,
                        'price': execution_price,
                        'value': trade_value,
                        'cost': transaction_cost,
                        'confidence': confidence
                    })

                    return True

        elif signal == -1 and current_position > 0:  # Sell signal and have position
            shares = current_position
            # Apply slippage (sell at slightly lower price)
            execution_price = price * (1 - self.slippage_rate)
            trade_value = execution_price * shares
            transaction_cost = self.calculate_transaction_cost(execution_price, shares)
            net_proceeds = trade_value - transaction_cost

            # Execute sell
            self.cash += net_proceeds
            self.positions[symbol] = 0

            # Record trade
            self.trades.append({
                'date': date,
                'symbol': symbol,
                'action': 'SELL',
                'shares': shares,
                'price': execution_price,
                'value': trade_value,
                'cost': transaction_cost,
                'confidence': confidence
            })

            return True

        return False

    def get_portfolio_value(self, current_price):
        """Calculate current portfolio value"""
        stock_value = sum(shares * current_price for shares in self.positions.values())
        return self.cash + stock_value

    def update_portfolio(self, current_price, date):
        """Update portfolio tracking"""
        portfolio_value = self.get_portfolio_value(current_price)
        self.portfolio_value.append(portfolio_value)
        self.equity_curve.append(portfolio_value)
        self.dates.append(date)


class Backtester:
    def __init__(self, strategy=None):
        self.strategy = strategy or TradingStrategy()
        self.results = None

    def generate_signals(self, predictions, method='threshold', threshold=0.02):
        """
        Convert model predictions to trading signals

        Args:
            predictions: DataFrame with 'predicted' and 'actual' returns
            method: 'threshold', 'quantile', or 'directional'
            threshold: threshold for signal generation
        """
        signals = pd.Series(0, index=predictions.index)  # Default: hold

        if method == 'threshold':
            # Buy if predicted return > threshold, sell if < -threshold
            signals[predictions['predicted'] > threshold] = 1  # Buy
            signals[predictions['predicted'] < -threshold] = -1  # Sell

        elif method == 'quantile':
            # Use top/bottom quantiles
            top_quantile = predictions['predicted'].quantile(0.7)
            bottom_quantile = predictions['predicted'].quantile(0.3)
            signals[predictions['predicted'] > top_quantile] = 1
            signals[predictions['predicted'] < bottom_quantile] = -1

        elif method == 'directional':
            # Simple directional strategy
            signals[predictions['predicted'] > 0] = 1  # Buy if positive prediction
            signals[predictions['predicted'] < 0] = -1  # Sell if negative prediction

        return signals

    def run_backtest(self, data, predictions, symbol='STOCK', signal_method='threshold'):
        """
        Run complete backtest

        Args:
            data: DataFrame with price data (must have 'Close' column)
            predictions: DataFrame with model predictions
            symbol: Stock symbol
            signal_method: Method for generating trading signals
        """
        print(f"🔄 Running backtest for {symbol}...")
        print(f"📅 Period: {data.index[0].date()} to {data.index[-1].date()}")
        print(f"📊 Total trading days: {len(data)}")

        # Align data and predictions
        common_dates = data.index.intersection(predictions.index)
        data_aligned = data.loc[common_dates]
        predictions_aligned = predictions.loc[common_dates]

        print(f"📊 Aligned trading days: {len(common_dates)}")

        # Generate trading signals
        signals = self.generate_signals(predictions_aligned, method=signal_method)

        # Run backtest day by day
        for date in common_dates:
            price = data_aligned.loc[date, 'Close']
            signal = signals.loc[date]
            confidence = abs(predictions_aligned.loc[date, 'predicted'])

            # Execute trade based on signal
            self.strategy.execute_trade(symbol, signal, price, date, confidence)

            # Update portfolio value
            self.strategy.update_portfolio(price, date)

        # Calculate performance metrics
        self.results = self.calculate_performance_metrics(data_aligned)

        print(f"✅ Backtest completed!")
        print(f"📊 Total trades executed: {len(self.strategy.trades)}")

        return self.results

    def calculate_performance_metrics(self, price_data):
        """Calculate comprehensive performance metrics"""
        if len(self.strategy.equity_curve) == 0:
            return None

        # Convert to pandas series for easier calculation
        equity_curve = pd.Series(self.strategy.equity_curve, index=self.strategy.dates)
        prices = price_data['Close']

        # Basic returns
        strategy_returns = equity_curve.pct_change().dropna()
        benchmark_returns = prices.pct_change().dropna()

        # Align returns
        common_dates = strategy_returns.index.intersection(benchmark_returns.index)
        strategy_returns = strategy_returns.loc[common_dates]
        benchmark_returns = benchmark_returns.loc[common_dates]

        # Performance calculations
        total_return = (equity_curve.iloc[-1] / self.strategy.initial_capital - 1) * 100
        benchmark_total_return = (prices.iloc[-1] / prices.iloc[0] - 1) * 100

        # Annualized metrics
        days = len(strategy_returns)
        annual_return = ((equity_curve.iloc[-1] / self.strategy.initial_capital) ** (252 / days) - 1) * 100
        benchmark_annual_return = ((prices.iloc[-1] / prices.iloc[0]) ** (252 / days) - 1) * 100

        # Risk metrics
        volatility = strategy_returns.std() * np.sqrt(252) * 100
        benchmark_volatility = benchmark_returns.std() * np.sqrt(252) * 100

        # Sharpe ratio (assuming 6% risk-free rate)
        risk_free_rate = 0.06
        sharpe_ratio = (annual_return / 100 - risk_free_rate) / (volatility / 100)
        benchmark_sharpe = (benchmark_annual_return / 100 - risk_free_rate) / (benchmark_volatility / 100)

        # Maximum drawdown
        running_max = equity_curve.expanding().max()
        drawdown = (equity_curve - running_max) / running_max * 100
        max_drawdown = drawdown.min()

        # Win rate
        winning_trades = 0
        total_trades = 0

        if len(self.strategy.trades) > 1:
            buy_trades = [t for t in self.strategy.trades if t['action'] == 'BUY']
            sell_trades = [t for t in self.strategy.trades if t['action'] == 'SELL']

            for buy, sell in zip(buy_trades, sell_trades):
                total_trades += 1
                if sell['price'] > buy['price']:
                    winning_trades += 1

        win_rate = (winning_trades / total_trades * 100) if total_trades > 0 else 0

        # Transaction costs
        total_costs = sum(trade['cost'] for trade in self.strategy.trades)

        results = {
            'total_return': total_return,
            'annual_return': annual_return,
            'benchmark_return': benchmark_total_return,
            'benchmark_annual_return': benchmark_annual_return,
            'outperformance': total_return - benchmark_total_return,
            'volatility': volatility,
            'benchmark_volatility': benchmark_volatility,
            'sharpe_ratio': sharpe_ratio,
            'benchmark_sharpe': benchmark_sharpe,
            'max_drawdown': max_drawdown,
            'win_rate': win_rate,
            'total_trades': len(self.strategy.trades),
            'total_costs': total_costs,
            'final_portfolio_value': equity_curve.iloc[-1],
            'equity_curve': equity_curve,
            'drawdown_series': drawdown
        }

        return results

    def print_performance_summary(self):
        """Print a comprehensive performance summary"""
        if not self.results:
            print("❌ No backtest results available. Run backtest first.")
            return

        print(f"\n📊 BACKTESTING PERFORMANCE SUMMARY")
        print("=" * 60)

        print(f"\n💰 RETURNS:")
        print(f"  Strategy Total Return:     {self.results['total_return']:+.2f}%")
        print(f"  Strategy Annual Return:    {self.results['annual_return']:+.2f}%")
        print(f"  Benchmark Total Return:    {self.results['benchmark_return']:+.2f}%")
        print(f"  Benchmark Annual Return:   {self.results['benchmark_annual_return']:+.2f}%")
        print(f"  Outperformance:           {self.results['outperformance']:+.2f}%")

        print(f"\n⚡ RISK METRICS:")
        print(f"  Strategy Volatility:       {self.results['volatility']:.2f}%")
        print(f"  Benchmark Volatility:      {self.results['benchmark_volatility']:.2f}%")
        print(f"  Strategy Sharpe Ratio:     {self.results['sharpe_ratio']:.2f}")
        print(f"  Benchmark Sharpe Ratio:    {self.results['benchmark_sharpe']:.2f}")
        print(f"  Maximum Drawdown:         {self.results['max_drawdown']:.2f}%")

        print(f"\n📈 TRADING STATISTICS:")
        print(f"  Total Trades:             {self.results['total_trades']}")
        print(f"  Win Rate:                 {self.results['win_rate']:.1f}%")
        print(f"  Total Transaction Costs:  ₹{self.results['total_costs']:,.0f}")
        print(f"  Final Portfolio Value:    ₹{self.results['final_portfolio_value']:,.0f}")

        # Performance rating
        if self.results['outperformance'] > 5:
            rating = "🏆 EXCELLENT"
        elif self.results['outperformance'] > 0:
            rating = "✅ GOOD"
        elif self.results['outperformance'] > -5:
            rating = "⚠️ AVERAGE"
        else:
            rating = "❌ POOR"

        print(f"\n🎯 OVERALL RATING: {rating}")