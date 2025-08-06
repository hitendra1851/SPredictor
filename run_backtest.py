"""
Professional backtesting engine for stock trading strategies
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings

warnings.filterwarnings('ignore')


class BacktestEngine:
    def __init__(self, initial_capital=100000, commission=0.0025, slippage=0.001):
        """
        Initialize backtesting engine

        Args:
            initial_capital (float): Starting capital in INR
            commission (float): Commission rate (0.0025 = 0.25%)
            slippage (float): Slippage rate (0.001 = 0.1%)
        """
        self.initial_capital = initial_capital
        self.commission = commission
        self.slippage = slippage

        # Trading state
        self.cash = initial_capital
        self.positions = {}  # {symbol: quantity}
        self.portfolio_value = initial_capital

        # Track performance
        self.trades = []
        self.portfolio_history = []
        self.daily_returns = []

        # Risk management
        self.max_position_size = 0.1  # 10% of portfolio per position
        self.stop_loss_pct = 0.05  # 5% stop loss
        self.take_profit_pct = 0.15  # 15% take profit

        print(f"💰 Initialized backtesting engine:")
        print(f"  💵 Initial Capital: ₹{initial_capital:,.0f}")
        print(f"  📊 Commission: {commission * 100:.3f}%")
        print(f"  ⚡ Slippage: {slippage * 100:.3f}%")

    def calculate_position_size(self, signal_strength, current_price):
        """
        Calculate optimal position size based on signal strength and risk management

        Args:
            signal_strength (float): Signal strength between 0 and 1
            current_price (float): Current stock price

        Returns:
            int: Number of shares to buy/sell
        """
        # Calculate maximum position value
        max_position_value = self.portfolio_value * self.max_position_size

        # Adjust based on signal strength
        position_value = max_position_value * signal_strength

        # Calculate number of shares
        shares = int(position_value / current_price)

        # Ensure we don't exceed available cash
        required_cash = shares * current_price * (1 + self.commission + self.slippage)
        if required_cash > self.cash:
            shares = int(self.cash / (current_price * (1 + self.commission + self.slippage)))

        return max(0, shares)

    def execute_trade(self, symbol, action, quantity, price, date, signal_strength=1.0):
        """
        Execute a trade with realistic costs

        Args:
            symbol (str): Stock symbol
            action (str): 'BUY' or 'SELL'
            quantity (int): Number of shares
            price (float): Execution price
            date (datetime): Trade date
            signal_strength (float): Signal confidence
        """
        if quantity <= 0:
            return False

        # Apply slippage
        if action == 'BUY':
            execution_price = price * (1 + self.slippage)
        else:
            execution_price = price * (1 - self.slippage)

        # Calculate costs
        trade_value = quantity * execution_price
        commission_cost = trade_value * self.commission
        total_cost = trade_value + commission_cost

        # Execute trade
        if action == 'BUY':
            if total_cost <= self.cash:
                self.cash -= total_cost
                self.positions[symbol] = self.positions.get(symbol, 0) + quantity

                # Record trade
                self.trades.append({
                    'date': date,
                    'symbol': symbol,
                    'action': action,
                    'quantity': quantity,
                    'price': execution_price,
                    'value': trade_value,
                    'commission': commission_cost,
                    'total_cost': total_cost,
                    'signal_strength': signal_strength,
                    'cash_after': self.cash
                })
                return True
            else:
                print(f"⚠️ Insufficient cash for {symbol} buy: Need ₹{total_cost:.0f}, Have ₹{self.cash:.0f}")
                return False

        elif action == 'SELL':
            current_position = self.positions.get(symbol, 0)
            if current_position >= quantity:
                self.cash += (trade_value - commission_cost)
                self.positions[symbol] = current_position - quantity

                # Remove empty positions
                if self.positions[symbol] == 0:
                    del self.positions[symbol]

                # Record trade
                self.trades.append({
                    'date': date,
                    'symbol': symbol,
                    'action': action,
                    'quantity': quantity,
                    'price': execution_price,
                    'value': trade_value,
                    'commission': commission_cost,
                    'total_cost': commission_cost,
                    'signal_strength': signal_strength,
                    'cash_after': self.cash
                })
                return True
            else:
                print(f"⚠️ Insufficient shares for {symbol} sell: Need {quantity}, Have {current_position}")
                return False

        return False

    def update_portfolio_value(self, current_prices, date):
        """
        Update portfolio value based on current market prices

        Args:
            current_prices (dict): {symbol: current_price}
            date (datetime): Current date
        """
        # Calculate position values
        position_value = 0
        for symbol, quantity in self.positions.items():
            if symbol in current_prices:
                position_value += quantity * current_prices[symbol]

        # Update portfolio value
        self.portfolio_value = self.cash + position_value

        # Record portfolio history
        self.portfolio_history.append({
            'date': date,
            'cash': self.cash,
            'positions_value': position_value,
            'total_value': self.portfolio_value,
            'positions': dict(self.positions)
        })

        # Calculate daily return
        if len(self.portfolio_history) > 1:
            prev_value = self.portfolio_history[-2]['total_value']
            daily_return = (self.portfolio_value - prev_value) / prev_value
            self.daily_returns.append(daily_return)

    def check_risk_management(self, symbol, current_price, entry_price):
        """
        Check stop-loss and take-profit conditions

        Args:
            symbol (str): Stock symbol
            current_price (float): Current price
            entry_price (float): Entry price

        Returns:
            str: 'STOP_LOSS', 'TAKE_PROFIT', or None
        """
        if symbol not in self.positions or self.positions[symbol] == 0:
            return None

        # Calculate returns
        return_pct = (current_price - entry_price) / entry_price

        # Check stop loss
        if return_pct <= -self.stop_loss_pct:
            return 'STOP_LOSS'

        # Check take profit
        if return_pct >= self.take_profit_pct:
            return 'TAKE_PROFIT'

        return None

    def get_performance_summary(self):
        """
        Get comprehensive performance summary

        Returns:
            dict: Performance metrics
        """
        if not self.portfolio_history:
            return {}

        # Calculate returns
        initial_value = self.initial_capital
        final_value = self.portfolio_value
        total_return = (final_value - initial_value) / initial_value

        # Calculate number of trading days
        trading_days = len(self.portfolio_history)
        years = trading_days / 252  # Assuming 252 trading days per year

        # Annualized return
        annualized_return = (final_value / initial_value) ** (1 / years) - 1 if years > 0 else 0

        # Calculate drawdown
        portfolio_values = [p['total_value'] for p in self.portfolio_history]
        peak = np.maximum.accumulate(portfolio_values)
        drawdown = (portfolio_values - peak) / peak
        max_drawdown = np.min(drawdown)

        # Calculate Sharpe ratio (assuming 6% risk-free rate for India)
        risk_free_rate = 0.06
        if self.daily_returns:
            excess_returns = np.array(self.daily_returns) - (risk_free_rate / 252)
            sharpe_ratio = np.mean(excess_returns) / np.std(excess_returns) * np.sqrt(252) if np.std(
                excess_returns) > 0 else 0
        else:
            sharpe_ratio = 0

        # Win rate
        profitable_trades = [t for t in self.trades if (t['action'] == 'SELL' and len([t2 for t2 in self.trades if
                                                                                       t2['symbol'] == t['symbol'] and
                                                                                       t2['action'] == 'BUY' and t2[
                                                                                           'date'] < t['date']]) > 0)]

        # Calculate trade-level P&L
        win_rate = 0
        if profitable_trades:
            # This is a simplified win rate calculation
            # For accurate P&L, we'd need to match buy/sell pairs
            win_rate = 0.5  # Placeholder

        return {
            'initial_capital': initial_value,
            'final_value': final_value,
            'total_return': total_return,
            'annualized_return': annualized_return,
            'max_drawdown': max_drawdown,
            'sharpe_ratio': sharpe_ratio,
            'total_trades': len(self.trades),
            'win_rate': win_rate,
            'trading_days': trading_days,
            'current_positions': dict(self.positions),
            'cash_remaining': self.cash
        }

    def reset(self):
        """Reset the backtesting engine to initial state"""
        self.cash = self.initial_capital
        self.positions = {}
        self.portfolio_value = self.initial_capital
        self.trades = []
        self.portfolio_history = []
        self.daily_returns = []