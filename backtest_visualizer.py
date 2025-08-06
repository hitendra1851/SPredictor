"""
Backtesting visualization module
"""
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from datetime import datetime
import os
from config import OUTPUT_DIR


class BacktestVisualizer:
    def __init__(self):
        plt.style.use('seaborn-v0_8')
        self.output_dir = OUTPUT_DIR
        os.makedirs(self.output_dir, exist_ok=True)

    def plot_equity_curve(self, backtester, price_data, symbol):
        """Plot strategy vs benchmark equity curves"""
        if not backtester.results:
            print("❌ No backtest results to plot")
            return

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 12))

        # Plot 1: Equity curves
        equity_curve = backtester.results['equity_curve']
        benchmark_curve = price_data['Close'] / price_data['Close'].iloc[0] * backtester.strategy.initial_capital

        ax1.plot(equity_curve.index, equity_curve.values,
                 label=f'Strategy (Return: {backtester.results["total_return"]:+.1f}%)',
                 linewidth=2, color='blue')
        ax1.plot(benchmark_curve.index, benchmark_curve.values,
                 label=f'Buy & Hold (Return: {backtester.results["benchmark_return"]:+.1f}%)',
                 linewidth=2, color='gray', alpha=0.7)

        ax1.set_title(f'{symbol} - Strategy vs Benchmark Performance', fontsize=14, fontweight='bold')
        ax1.set_ylabel('Portfolio Value (₹)')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'₹{x:,.0f}'))

        # Plot 2: Drawdown
        drawdown = backtester.results['drawdown_series']
        ax2.fill_between(drawdown.index, 0, drawdown.values,
                         color='red', alpha=0.3, label=f'Max Drawdown: {backtester.results["max_drawdown"]:.1f}%')
        ax2.plot(drawdown.index, drawdown.values, color='red', linewidth=1)
        ax2.set_title('Strategy Drawdown', fontsize=14, fontweight='bold')
        ax2.set_ylabel('Drawdown (%)')
        ax2.set_xlabel('Date')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()

        # Save plot
        filename = f"{symbol.replace('.NS', '')}_backtest_equity_curve.png"
        filepath = os.path.join(self.output_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        print(f"💾 Equity curve saved: {filepath}")

        plt.show()

    def plot_trade_analysis(self, backtester, symbol):
        """Plot trade analysis charts"""
        if not backtester.strategy.trades:
            print("❌ No trades to analyze")
            return

        trades_df = pd.DataFrame(backtester.strategy.trades)

        if len(trades_df) < 2:
            print("❌ Need at least 2 trades for analysis")
            return

        # Calculate trade returns
        buy_trades = trades_df[trades_df['action'] == 'BUY'].copy()
        sell_trades = trades_df[trades_df['action'] == 'SELL'].copy()

        if len(buy_trades) == 0 or len(sell_trades) == 0:
            print("❌ Need both buy and sell trades for analysis")
            return

        # Match buy and sell trades
        trade_returns = []
        for i in range(min(len(buy_trades), len(sell_trades))):
            buy_price = buy_trades.iloc[i]['price']
            sell_price = sell_trades.iloc[i]['price']
            trade_return = (sell_price - buy_price) / buy_price * 100
            trade_returns.append(trade_return)

        if not trade_returns:
            print("❌ No completed trades found")
            return

        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))

        # Plot 1: Trade returns distribution
        ax1.hist(trade_returns, bins=20, alpha=0.7, color='skyblue', edgecolor='black')
        ax1.axvline(np.mean(trade_returns), color='red', linestyle='--',
                    label=f'Mean: {np.mean(trade_returns):.2f}%')
        ax1.set_title('Trade Returns Distribution')
        ax1.set_xlabel('Return (%)')
        ax1.set_ylabel('Frequency')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Plot 2: Cumulative trade returns
        cumulative_returns = np.cumsum(trade_returns)
        ax2.plot(range(len(cumulative_returns)), cumulative_returns,
                 marker='o', linewidth=2, markersize=4)
        ax2.set_title('Cumulative Trade Returns')
        ax2.set_xlabel('Trade Number')
        ax2.set_ylabel('Cumulative Return (%)')
        ax2.grid(True, alpha=0.3)

        # Plot 3: Monthly trade frequency
        trades_df['date'] = pd.to_datetime(trades_df['date'])
        monthly_trades = trades_df.groupby(trades_df['date'].dt.to_period('M')).size()
        monthly_trades.plot(kind='bar', ax=ax3, color='lightgreen')
        ax3.set_title('Monthly Trading Frequency')
        ax3.set_xlabel('Month')
        ax3.set_ylabel('Number of Trades')
        ax3.tick_params(axis='x', rotation=45)
        ax3.grid(True, alpha=0.3)

        # Plot 4: Win/Loss analysis
        winning_trades = [r for r in trade_returns if r > 0]
        losing_trades = [r for r in trade_returns if r <= 0]

        categories = ['Winning\nTrades', 'Losing\nTrades']
        counts = [len(winning_trades), len(losing_trades)]
        avg_returns = [np.mean(winning_trades) if winning_trades else 0,
                       np.mean(losing_trades) if losing_trades else 0]

        bars = ax4.bar(categories, counts, color=['green', 'red'], alpha=0.7)
        ax4.set_title('Win/Loss Analysis')
        ax4.set_ylabel('Number of Trades')

        # Add average return labels on bars
        for bar, avg_ret in zip(bars, avg_returns):
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width() / 2., height + 0.5,
                     f'Avg: {avg_ret:.1f}%', ha='center', va='bottom', fontweight='bold')

        ax4.grid(True, alpha=0.3)

        plt.tight_layout()

        # Save plot
        filename = f"{symbol.replace('.NS', '')}_trade_analysis.png"
        filepath = os.path.join(self.output_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        print(f"💾 Trade analysis saved: {filepath}")

        plt.show()

    def plot_performance_comparison(self, results_dict, title="Strategy Comparison"):
        """Compare multiple strategies or models"""
        if not results_dict:
            print("❌ No results to compare")
            return

        metrics = ['total_return', 'annual_return', 'sharpe_ratio', 'max_drawdown', 'win_rate']
        metric_labels = ['Total Return (%)', 'Annual Return (%)', 'Sharpe Ratio', 'Max Drawdown (%)', 'Win Rate (%)']

        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.flatten()

        for i, (metric, label) in enumerate(zip(metrics, metric_labels)):
            if i >= len(axes):
                break

            strategy_names = list(results_dict.keys())
            values = [results_dict[name].get(metric, 0) for name in strategy_names]

            bars = axes[i].bar(strategy_names, values,
                               color=plt.cm.Set3(np.linspace(0, 1, len(strategy_names))))
            axes[i].set_title(label, fontweight='bold')
            axes[i].set_ylabel(label)
            axes[i].tick_params(axis='x', rotation=45)
            axes[i].grid(True, alpha=0.3)

            # Add value labels on bars
            for bar, value in zip(bars, values):
                height = bar.get_height()
                axes[i].text(bar.get_x() + bar.get_width() / 2., height,
                             f'{value:.1f}', ha='center', va='bottom', fontweight='bold')

        # Remove empty subplot
        if len(axes) > len(metrics):
            axes[-1].remove()

        plt.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout()

        # Save plot
        filename = "strategy_comparison.png"
        filepath = os.path.join(self.output_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        print(f"💾 Strategy comparison saved: {filepath}")

        plt.show()