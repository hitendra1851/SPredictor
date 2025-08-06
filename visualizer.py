"""
Visualization module for stock analysis
"""
import matplotlib.pyplot as plt
import pandas as pd
import os
from config import OUTPUT_DIR, SAVE_CHARTS, CHART_FORMAT


class StockVisualizer:
    def __init__(self):
        self.output_dir = OUTPUT_DIR
        self.save_charts = SAVE_CHARTS
        self.chart_format = CHART_FORMAT

        # Create output directory
        os.makedirs(self.output_dir, exist_ok=True)

    def _save_chart(self, filename):
        """Save chart if enabled"""
        if self.save_charts:
            filepath = os.path.join(self.output_dir, f"{filename}.{self.chart_format}")
            plt.savefig(filepath, dpi=300, bbox_inches='tight')
            print(f"💾 Chart saved: {filepath}")

    def plot_enhanced_analysis(self, df, symbol):
        """Create comprehensive stock analysis visualization"""
        fig, axes = plt.subplots(4, 1, figsize=(15, 16))

        # Plot 1: Price and Moving Averages
        axes[0].plot(df.index, df['Close'], label='Close Price', linewidth=2, color='black')
        axes[0].plot(df.index, df['SMA_20'], label='SMA 20', alpha=0.7, color='blue')
        axes[0].plot(df.index, df['SMA_50'], label='SMA 50', alpha=0.7, color='red')

        if 'BB_Upper' in df.columns:
            axes[0].fill_between(df.index, df['BB_Upper'], df['BB_Lower'],
                                 alpha=0.2, color='gray', label='Bollinger Bands')
        if 'VWAP' in df.columns:
            axes[0].plot(df.index, df['VWAP'], label='VWAP', alpha=0.8, color='orange')

        axes[0].set_title(f'{symbol} - Enhanced Price Analysis')
        axes[0].set_ylabel('Price (INR)')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # Plot 2: RSI and Stochastic
        ax2_twin = axes[1].twinx()
        axes[1].plot(df.index, df['RSI_14'], label='RSI', color='purple', linewidth=2)
        axes[1].axhline(y=70, color='r', linestyle='--', alpha=0.7, label='Overbought')
        axes[1].axhline(y=30, color='g', linestyle='--', alpha=0.7, label='Oversold')
        axes[1].set_ylabel('RSI', color='purple')
        axes[1].set_ylim(0, 100)

        if 'Stoch_K' in df.columns:
            ax2_twin.plot(df.index, df['Stoch_K'], label='Stoch %K', color='orange', alpha=0.7)
            ax2_twin.plot(df.index, df['Stoch_D'], label='Stoch %D', color='red', alpha=0.7)
            ax2_twin.set_ylabel('Stochastic', color='orange')
            ax2_twin.set_ylim(0, 100)

        axes[1].set_title('Momentum Indicators: RSI & Stochastic')
        axes[1].legend(loc='upper left')
        if 'Stoch_K' in df.columns:
            ax2_twin.legend(loc='upper right')
        axes[1].grid(True, alpha=0.3)

        # Plot 3: MACD
        axes[2].plot(df.index, df['MACD'], label='MACD', color='blue', linewidth=2)
        axes[2].plot(df.index, df['MACD_Signal'], label='Signal Line', color='red', linewidth=2)
        axes[2].bar(df.index, df['MACD_Histogram'], label='Histogram', alpha=0.6, color='gray')
        axes[2].axhline(y=0, color='black', linestyle='-', alpha=0.3)
        axes[2].set_title('MACD')
        axes[2].set_ylabel('MACD')
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)

        # Plot 4: Volume Analysis
        axes[3].bar(df.index, df['Volume'], alpha=0.6, color='lightblue', label='Volume')
        axes[3].plot(df.index, df['Volume_SMA'], color='red', linewidth=2, label='Volume SMA')

        if 'OBV' in df.columns:
            ax4_twin = axes[3].twinx()
            ax4_twin.plot(df.index, df['OBV'], color='green', linewidth=2, label='OBV')
            ax4_twin.set_ylabel('OBV', color='green')
            ax4_twin.legend(loc='upper right')

        axes[3].set_title('Volume Analysis')
        axes[3].set_ylabel('Volume', color='blue')
        axes[3].set_xlabel('Date')
        axes[3].legend(loc='upper left')
        axes[3].grid(True, alpha=0.3)

        plt.tight_layout()
        self._save_chart(f"{symbol.replace('.NS', '')}_technical_analysis")
        plt.show()

    def plot_data_splits(self, datasets, symbol):
        """Visualize train/validation/test splits"""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        axes = axes.flatten()

        tasks = list(datasets.keys())

        for i, task in enumerate(tasks[:4]):
            if task not in datasets:
                continue

            dataset = datasets[task]
            ax = axes[i]

            # Plot data splits
            ax.scatter(dataset['train_dates'], dataset['y_train'],
                       alpha=0.6, s=10, color='blue', label='Train')
            ax.scatter(dataset['val_dates'], dataset['y_val'],
                       alpha=0.6, s=10, color='orange', label='Validation')
            ax.scatter(dataset['test_dates'], dataset['y_test'],
                       alpha=0.6, s=10, color='red', label='Test')

            ax.set_title(f'{task.replace("_", " ").title()}')
            ax.set_ylabel('Target Value')
            ax.legend()
            ax.grid(True, alpha=0.3)
            plt.setp(ax.get_xticklabels(), rotation=45, ha='right')

        plt.suptitle(f'{symbol} - Train/Validation/Test Splits', fontsize=16)
        plt.tight_layout()
        self._save_chart(f"{symbol.replace('.NS', '')}_data_splits")
        plt.show()

    def plot_feature_importance(self, feature_names, importance_scores, title="Feature Importance"):
        """Plot feature importance"""
        plt.figure(figsize=(12, 8))

        # Sort features by importance
        sorted_indices = sorted(range(len(importance_scores)), key=lambda i: importance_scores[i], reverse=True)
        sorted_features = [feature_names[i] for i in sorted_indices]
        sorted_scores = [importance_scores[i] for i in sorted_indices]

        # Plot top 20 features
        top_features = sorted_features[:20]
        top_scores = sorted_scores[:20]

        plt.barh(range(len(top_features)), top_scores)
        plt.yticks(range(len(top_features)), top_features)
        plt.xlabel('Importance Score')
        plt.title(title)
        plt.gca().invert_yaxis()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        self._save_chart(f"feature_importance_{title.lower().replace(' ', '_')}")
        plt.show()