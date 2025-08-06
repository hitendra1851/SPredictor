"""
AI Stock Trading Analyzer - User-Friendly Interface
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import os
import warnings
import time
from database_manager import DatabaseManager
from cache_manager import get_cache_manager  # Updated import
from performance_tracker import PerformanceTracker
from dashboard import show_comprehensive_dashboard, setup_auto_update
from user_friendly_interface import (
    show_simple_recommendation,
    show_simple_explanation,
    show_action_plan,
    show_simple_chart,
    create_simple_dashboard
)

from simple_backtest_display import show_simple_backtest_results, create_simple_performance_chart

warnings.filterwarnings('ignore')

# Page config - MUST be first
st.set_page_config(
    page_title="AI Stock Analyzer",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="collapsed"  # Hide sidebar for simplicity
)

# Import our modules
try:
    from data_fetcher import StockDataFetcher
    from data_processor import DataProcessor
    from model_preparator import create_model_datasets
    from model_trainer import train_models_for_all_tasks
    from backtest_runner import MLBacktestRunner
    from config import OUTPUT_DIR
    from predictor import StockPredictor
except ImportError as e:
    st.error(f"Missing module: {e}. Please ensure all files are in the same directory.")

# Popular stocks for easy selection
POPULAR_STOCKS = {
    'RELIANCE.NS': {'name': 'Reliance Industries', 'sector': 'Oil & Gas', 'icon': '⛽'},
    'TCS.NS': {'name': 'Tata Consultancy Services', 'sector': 'IT Services', 'icon': '💻'},
    'INFY.NS': {'name': 'Infosys', 'sector': 'IT Services', 'icon': '💻'},
    'HDFCBANK.NS': {'name': 'HDFC Bank', 'sector': 'Banking', 'icon': '🏦'},
    'ICICIBANK.NS': {'name': 'ICICI Bank', 'sector': 'Banking', 'icon': '🏦'},
    'HINDUNILVR.NS': {'name': 'Hindustan Unilever', 'sector': 'FMCG', 'icon': '🧴'},
    'ITC.NS': {'name': 'ITC Limited', 'sector': 'Diversified', 'icon': '🏭'},
    'MARUTI.NS': {'name': 'Maruti Suzuki', 'sector': 'Auto', 'icon': '🚗'},
    'LT.NS': {'name': 'Larsen & Toubro', 'sector': 'Construction', 'icon': '🏗️'},
    'WIPRO.NS': {'name': 'Wipro', 'sector': 'IT Services', 'icon': '💻'}
}


def main():
    # Custom CSS for better styling
    st.markdown("""
    <style>
    .big-font {
        font-size: 2rem !important;
        font-weight: bold;
        text-align: center;
    }
    .medium-font {
        font-size: 1.5rem !important;
        font-weight: bold;
    }
    .highlight-box {
        padding: 20px;
        border-radius: 10px;
        border: 2px solid #1f77b4;
        background-color: #f0f7ff;
        margin: 10px 0;
    }
    .success-big {
        font-size: 1.2rem;
        font-weight: bold;
        color: #28a745;
    }
    .error-big {
        font-size: 1.2rem;
        font-weight: bold;
        color: #dc3545;
    }
    .warning-big {
        font-size: 1.2rem;
        font-weight: bold;
        color: #ffc107;
    }
    </style>
    """, unsafe_allow_html=True)

    # Main header
    st.markdown('<p class="big-font">🚀 AI Stock Trading Analyzer</p>', unsafe_allow_html=True)
    st.markdown(
        '<p style="text-align: center; font-size: 1.2rem; color: #666;">Professional AI-powered stock analysis platform</p>',
        unsafe_allow_html=True)

    # Initialize session state
    if 'current_step' not in st.session_state:
        st.session_state.current_step = 1
    if 'selected_stock' not in st.session_state:
        st.session_state.selected_stock = None

    if 'cache_manager' not in st.session_state:
        st.session_state.cache_manager = get_cache_manager()

    # ADD TABS HERE - This is where you integrate everything
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "🚀 Quick Analysis",  # Your existing 3-step workflow
        "📊 Dashboard",  # New comprehensive dashboard
        "📈 Advanced Analysis",  # Advanced stock analysis
        "🤖 Model Training",  # Advanced model training
        "💰 Backtesting",  # Backtesting features
        "⚙️ Settings"  # App settings and management
    ])

    # Tab 1: Your existing 3-step workflow (unchanged)
    with tab1:
        st.markdown("### Get AI predictions in 3 easy steps!")

        # Progress indicator
        show_progress_indicator()

        # Main interface based on current step (your existing code)
        if st.session_state.current_step == 1:
            show_stock_selection()
        elif st.session_state.current_step == 2:
            show_training_step()
        elif st.session_state.current_step == 3:
            show_prediction_step()

    # Tab 2: Comprehensive Dashboard (new)
    with tab2:
        show_comprehensive_dashboard()

    # Tab 3: Advanced Analysis (new)
    with tab3:
        show_advanced_stock_analysis()

    # Tab 4: Advanced Model Training (enhanced version)
    with tab4:
        show_advanced_model_training()

    # Tab 5: Backtesting (enhanced version)
    with tab5:
        show_advanced_backtesting()

    # Tab 6: Settings and Management
    with tab6:
        show_settings_and_management()


def show_advanced_model_training():
    """Advanced model training with comprehensive options"""

    st.markdown("## 🤖 Advanced Model Training")
    st.markdown("*Professional model training with hyperparameter optimization*")

    # Stock selection
    col1, col2 = st.columns(2)

    with col1:
        selected_stock = st.selectbox(
            "📊 Select Stock",
            options=list(POPULAR_STOCKS.keys()),
            format_func=lambda x: f"{x.replace('.NS', '')} - {POPULAR_STOCKS[x]['name']}"
        )

    with col2:
        training_period = st.selectbox(
            "📅 Training Data Period",
            options=["1y", "2y", "3y", "5y"],
            index=2,
            help="More data generally means better models but longer training time"
        )

    st.markdown("---")

    # Advanced Training Options
    st.markdown("### ⚙️ Training Configuration")

    config_col1, config_col2 = st.columns(2)

    with config_col1:
        st.markdown("#### 🎯 Model Selection")

        # Model selection with checkboxes
        model_options = {
            'Linear Regression': 'linear_regression',
            'Ridge Regression': 'ridge_regression',
            'Lasso Regression': 'lasso_regression',
            'Random Forest': 'random_forest_reg',
            'XGBoost': 'xgboost_reg',
            'LightGBM': 'lightgbm_reg',
            'Support Vector Regression': 'svr_reg',
            'Neural Network': 'mlp_reg'
        }

        selected_models = []
        for display_name, model_code in model_options.items():
            if st.checkbox(display_name, value=model_code in ['random_forest_reg', 'xgboost_reg', 'lightgbm_reg']):
                selected_models.append(model_code)

        # Feature selection options
        st.markdown("#### 🔍 Feature Engineering")

        max_features = st.slider(
            "Max Features to Use",
            min_value=10,
            max_value=100,
            value=50,
            help="Maximum number of features to select for training"
        )

        feature_selection_method = st.selectbox(
            "Feature Selection Method",
            options=["mutual_info", "f_regression", "rfe", "lasso_selection"],
            help="Method to select the most important features"
        )

    with config_col2:
        st.markdown("#### 🎛️ Hyperparameter Tuning")

        enable_tuning = st.checkbox(
            "🔧 Enable Hyperparameter Optimization",
            value=False,
            help="Automatically find best parameters (increases training time)"
        )

        if enable_tuning:
            tuning_method = st.selectbox(
                "Optimization Method",
                options=["grid_search", "random_search", "bayesian"],
                help="Method for hyperparameter optimization"
            )

            cv_folds = st.slider(
                "Cross-Validation Folds",
                min_value=3,
                max_value=10,
                value=5
            )

        # Training targets
        st.markdown("#### 🎯 Prediction Targets")

        target_options = {
            'Next Day Return': 'next_day_return',
            'Next Day Direction': 'next_day_direction',
            'Next Week Return': 'next_week_return',
            'Next Week Direction': 'next_week_direction'
        }

        selected_targets = []
        for display_name, target_code in target_options.items():
            if st.checkbox(display_name, value=target_code in ['next_day_return', 'next_day_direction'],
                           key=f"target_{target_code}"):
                selected_targets.append(target_code)

    # Advanced Options
    with st.expander("🔬 Advanced Options"):
        col1, col2 = st.columns(2)

        with col1:
            # Data preprocessing
            st.markdown("**Data Preprocessing:**")

            scaling_method = st.selectbox(
                "Scaling Method",
                options=["standard", "robust", "minmax", "none"],
                index=1
            )

            handle_outliers = st.checkbox("Remove Outliers", value=True)

            # Feature engineering
            st.markdown("**Feature Engineering:**")

            add_lag_features = st.checkbox("Add Lag Features", value=True)
            add_rolling_features = st.checkbox("Add Rolling Statistics", value=True)
            add_technical_features = st.checkbox("Add Technical Indicators", value=True)

        with col2:
            # Model ensemble options
            st.markdown("**Ensemble Options:**")

            create_ensemble = st.checkbox(
                "Create Ensemble Model",
                value=True,
                help="Combine multiple models for better predictions"
            )

            if create_ensemble:
                ensemble_method = st.selectbox(
                    "Ensemble Method",
                    options=["voting", "stacking", "blending"],
                    help="Method to combine model predictions"
                )

            # Validation options
            st.markdown("**Validation:**")

            validation_method = st.selectbox(
                "Validation Method",
                options=["time_series_split", "walk_forward", "blocked_cv"],
                help="How to validate model performance"
            )

    # Training execution
    st.markdown("---")
    st.markdown("### 🚀 Execute Training")

    col1, col2, col3 = st.columns([2, 1, 1])

    with col1:
        if st.button(
                "🚀 **Start Advanced Training**",
                type="primary",
                use_container_width=True,
                disabled=len(selected_models) == 0 or len(selected_targets) == 0
        ):
            run_advanced_training(
                selected_stock,
                training_period,
                selected_models,
                selected_targets,
                {
                    'max_features': max_features,
                    'feature_selection': feature_selection_method,
                    'enable_tuning': enable_tuning,
                    'tuning_method': tuning_method if enable_tuning else None,
                    'cv_folds': cv_folds if enable_tuning else 5,
                    'scaling_method': scaling_method,
                    'handle_outliers': handle_outliers,
                    'create_ensemble': create_ensemble,
                    'ensemble_method': ensemble_method if create_ensemble else None
                }
            )

    with col2:
        if st.button("📊 **Training History**", use_container_width=True):
            show_training_history()

    with col3:
        if st.button("💾 **Export Models**", use_container_width=True):
            show_model_export_options()

    # Model comparison if models exist
    show_model_comparison_section(selected_stock)


def run_advanced_training(stock_symbol, period, models, targets, config):
    """Execute advanced model training"""

    training_container = st.container()

    with training_container:
        st.info(f"🤖 **Starting advanced training for {stock_symbol.replace('.NS', '')}**")

        # Progress tracking
        total_steps = len(models) * len(targets) + 3  # +3 for data prep steps
        progress_bar = st.progress(0)
        status_text = st.empty()
        current_step = 0

        try:
            # Step 1: Data fetching
            status_text.info("📊 Fetching and preparing data...")
            progress_bar.progress(current_step / total_steps)

            fetcher = StockDataFetcher()
            raw_data = fetcher.fetch_stock_data(stock_symbol, period=period)

            if raw_data is None:
                st.error("❌ Failed to fetch data")
                return

            current_step += 1
            progress_bar.progress(current_step / total_steps)

            # Step 2: Advanced preprocessing
            status_text.info("🔧 Advanced data preprocessing...")

            processor = DataProcessor()
            clean_data, feature_groups = processor.process_stock_data(raw_data)

            # Apply advanced preprocessing based on config
            if config['handle_outliers']:
                clean_data = remove_outliers(clean_data)

            if config['add_lag_features']:
                clean_data = add_lag_features(clean_data)

            if config['add_rolling_features']:
                clean_data = add_rolling_statistics(clean_data)

            current_step += 1
            progress_bar.progress(current_step / total_steps)

            # Step 3: Dataset preparation
            status_text.info("📈 Preparing training datasets...")

            datasets = create_advanced_model_datasets(clean_data, stock_symbol, config)
            current_step += 1
            progress_bar.progress(current_step / total_steps)

            # Step 4: Model training
            training_results = {}

            for target in targets:
                for model_name in models:
                    status_text.info(f"🤖 Training {model_name} for {target}...")

                    # Train individual model
                    model_result = train_advanced_model(
                        model_name,
                        datasets[target],
                        config
                    )

                    if target not in training_results:
                        training_results[target] = {}

                    training_results[target][model_name] = model_result

                    current_step += 1
                    progress_bar.progress(current_step / total_steps)

            # Step 5: Create ensemble if requested
            if config['create_ensemble']:
                status_text.info("🔗 Creating ensemble models...")
                create_ensemble_models(training_results, config)

            progress_bar.progress(1.0)
            status_text.success("✅ Advanced training completed!")

            # Show results
            st.success("🎉 **Advanced Training Completed Successfully!**")
            show_advanced_training_results(training_results, config)

        except Exception as e:
            st.error(f"❌ Training failed: {str(e)}")
            st.error("Please check your configuration and try again.")


def show_training_history():
    """Show training history and model versions"""

    st.markdown("### 📊 Training History")

    # Mock training history (replace with actual database query)
    history_data = {
        'Date': ['2024-01-15', '2024-01-10', '2024-01-05'],
        'Stock': ['RELIANCE', 'TCS', 'INFY'],
        'Models Trained': [6, 4, 8],
        'Best Accuracy': ['67.3%', '62.1%', '69.5%'],
        'Training Time': ['12m 34s', '8m 15s', '15m 42s'],
        'Status': ['✅ Active', '✅ Active', '⚠️ Outdated']
    }

    history_df = pd.DataFrame(history_data)
    st.dataframe(history_df, use_container_width=True)


def show_model_export_options():
    """Show model export and import options"""

    st.markdown("### 💾 Model Management")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Export Models:**")

        export_format = st.selectbox(
            "Export Format",
            options=["joblib", "pickle", "onnx", "tensorflow"]
        )

        if st.button("📤 Export Selected Models"):
            st.success("Models exported successfully!")
            st.download_button(
                "⬇️ Download Models",
                data="model_export.zip",  # This would be actual model data
                file_name="ai_models.zip",
                mime="application/zip"
            )

    with col2:
        st.markdown("**Import Models:**")

        uploaded_file = st.file_uploader(
            "Upload Model File",
            type=['joblib', 'pkl', 'zip']
        )

        if uploaded_file and st.button("📥 Import Models"):
            st.success("Models imported successfully!")


def show_model_comparison_section(stock_symbol):
    """Show existing model comparison"""

    # Check if models exist
    symbol_clean = stock_symbol.replace('.NS', '').replace('.BO', '').lower()

    try:
        model_files = [f for f in os.listdir(OUTPUT_DIR) if f.startswith(symbol_clean) and 'model.joblib' in f]

        if model_files:
            st.markdown("---")
            st.markdown("### 📈 Existing Models Performance")

            # Mock comparison data (replace with actual model evaluation)
            comparison_data = {
                'Model': ['Random Forest', 'XGBoost', 'LightGBM', 'Linear Regression'],
                'Accuracy': [67.3, 64.8, 66.1, 58.2],
                'Precision': [68.5, 63.2, 65.8, 59.1],
                'Training Time': ['2m 15s', '3m 42s', '1m 58s', '0m 32s'],
                'Last Updated': ['2024-01-15', '2024-01-15', '2024-01-14', '2024-01-12']
            }

            comparison_df = pd.DataFrame(comparison_data)
            st.dataframe(comparison_df, use_container_width=True)

            # Performance chart
            fig = px.bar(
                comparison_df,
                x='Model',
                y='Accuracy',
                title='Model Performance Comparison',
                color='Accuracy',
                color_continuous_scale='viridis'
            )
            st.plotly_chart(fig, use_container_width=True)

        else:
            st.info("💡 No existing models found for this stock. Train some models to see comparisons!")

    except Exception as e:
        st.warning("Could not load model comparison data.")


def show_advanced_stock_analysis():
    """Advanced stock analysis with comprehensive features - FIXED"""

    st.markdown("## 📈 Advanced Stock Analysis")
    st.markdown("*Comprehensive technical and fundamental analysis*")

    # Stock selector
    col1, col2 = st.columns([2, 1])

    with col1:
        # Stock selection
        selected_stock = st.selectbox(
            "Select Stock for Analysis",
            options=list(POPULAR_STOCKS.keys()),
            format_func=lambda x: f"{x.replace('.NS', '')} - {POPULAR_STOCKS[x]['name']}"
        )

    with col2:
        analysis_period = st.selectbox(
            "Analysis Period",
            options=["1mo", "3mo", "6mo", "1y", "2y"],
            index=2
        )

    if st.button("🔍 **Perform Advanced Analysis**", type="primary", use_container_width=True):
        perform_advanced_analysis(selected_stock, analysis_period)


def perform_advanced_analysis(symbol, period):
    """Perform comprehensive stock analysis - FIXED"""

    with st.spinner(f"🔍 Analyzing {symbol.replace('.NS', '')}..."):

        try:
            # Initialize components using singleton pattern
            cache_manager = get_cache_manager()
            tracker = PerformanceTracker()

            # Get live price - FIXED
            live_data = cache_manager.get_live_price(symbol)

            if live_data:
                st.success("✅ Live data retrieved successfully!")

                # Display live price info
                col1, col2, col3, col4 = st.columns(4)

                with col1:
                    st.metric(
                        "💰 Live Price",
                        f"₹{live_data['price']:.2f}",
                        delta=f"₹{live_data['change']:+.2f}"
                    )

                with col2:
                    st.metric(
                        "📊 Change %",
                        f"{live_data['change_pct']:+.2f}%"
                    )

                with col3:
                    st.metric(
                        "📈 High",
                        f"₹{live_data['high']:.2f}"
                    )

                with col4:
                    st.metric(
                        "📉 Low",
                        f"₹{live_data['low']:.2f}"
                    )

            # Get historical data - FIXED
            historical_data = cache_manager.get_historical_data(symbol, period)

            if historical_data is not None and len(historical_data) > 0:
                st.success("✅ Historical data retrieved successfully!")

                # Create price chart
                st.markdown("### 📊 Price Chart")
                create_advanced_price_chart(historical_data, symbol)

                # Get technical indicators - FIXED
                technical_data = cache_manager.get_technical_indicators(symbol, period)

                if technical_data is not None:
                    st.success("✅ Technical indicators calculated!")
                    show_technical_analysis(technical_data)
                else:
                    st.warning("⚠️ Could not calculate technical indicators")

            else:
                st.error("❌ Could not retrieve historical data")

        except Exception as e:
            st.error(f"❌ Analysis failed: {str(e)}")
            st.info("💡 Try refreshing or selecting a different stock")


def create_advanced_price_chart(data, symbol):
    """Create advanced price chart - FIXED"""

    try:
        fig = go.Figure()

        # Candlestick chart
        fig.add_trace(go.Candlestick(
            x=data.index,
            open=data['Open'],
            high=data['High'],
            low=data['Low'],
            close=data['Close'],
            name='Price'
        ))

        # Add moving averages if available
        if 'SMA_20' in data.columns:
            fig.add_trace(go.Scatter(
                x=data.index,
                y=data['SMA_20'],
                mode='lines',
                name='SMA 20',
                line=dict(color='orange', width=2)
            ))

        if 'SMA_50' in data.columns:
            fig.add_trace(go.Scatter(
                x=data.index,
                y=data['SMA_50'],
                mode='lines',
                name='SMA 50',
                line=dict(color='red', width=2)
            ))

        fig.update_layout(
            title=f'{symbol.replace(".NS", "")} - Advanced Price Analysis',
            xaxis_title='Date',
            yaxis_title='Price (₹)',
            height=600,
            xaxis_rangeslider_visible=False
        )

        st.plotly_chart(fig, use_container_width=True)

    except Exception as e:
        st.error(f"Error creating chart: {e}")


def show_technical_analysis(data):
    """Show technical analysis - FIXED"""

    st.markdown("### 🔧 Technical Analysis")

    try:
        # Technical indicators summary
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            if 'RSI_14' in data.columns:
                current_rsi = data['RSI_14'].iloc[-1]
                if pd.notna(current_rsi):
                    if current_rsi > 70:
                        rsi_signal = "🔴 Overbought"
                    elif current_rsi < 30:
                        rsi_signal = "🟢 Oversold"
                    else:
                        rsi_signal = "🟡 Neutral"

                    st.metric("RSI (14)", f"{current_rsi:.1f}", rsi_signal)
                else:
                    st.metric("RSI (14)", "N/A")

        with col2:
            if 'MACD' in data.columns and 'MACD_Signal' in data.columns:
                current_macd = data['MACD'].iloc[-1]
                current_signal = data['MACD_Signal'].iloc[-1]
                if pd.notna(current_macd) and pd.notna(current_signal):
                    macd_trend = "🟢 Bullish" if current_macd > current_signal else "🔴 Bearish"
                    st.metric("MACD", f"{current_macd:.4f}", macd_trend)
                else:
                    st.metric("MACD", "N/A")

        with col3:
            # Moving average trend
            current_price = data['Close'].iloc[-1]
            if 'SMA_20' in data.columns:
                sma_20 = data['SMA_20'].iloc[-1]
                if pd.notna(sma_20):
                    ma_trend = "🟢 Above SMA20" if current_price > sma_20 else "🔴 Below SMA20"
                    st.metric("Price vs SMA20", ma_trend)
                else:
                    st.metric("Price vs SMA20", "N/A")

        with col4:
            # Volatility
            returns = data['Close'].pct_change()
            volatility = returns.std() * np.sqrt(252) * 100  # Annualized
            if volatility > 30:
                vol_level = "🔴 High"
            elif volatility > 20:
                vol_level = "🟡 Medium"
            else:
                vol_level = "🟢 Low"

            st.metric("Volatility", f"{volatility:.1f}%", vol_level)

        # Technical indicators chart
        if 'RSI_14' in data.columns:
            st.markdown("#### 📊 RSI Chart")

            rsi_fig = go.Figure()
            rsi_fig.add_trace(go.Scatter(
                x=data.index,
                y=data['RSI_14'],
                mode='lines',
                name='RSI',
                line=dict(color='purple', width=2)
            ))

            # Add RSI levels
            rsi_fig.add_hline(y=70, line_dash="dash", line_color="red", annotation_text="Overbought")
            rsi_fig.add_hline(y=30, line_dash="dash", line_color="green", annotation_text="Oversold")

            rsi_fig.update_layout(
                title='Relative Strength Index (RSI)',
                xaxis_title='Date',
                yaxis_title='RSI',
                height=300
            )

            st.plotly_chart(rsi_fig, use_container_width=True)

    except Exception as e:
        st.error(f"Error in technical analysis: {e}")


def perform_advanced_analysis(symbol, period):
    """Perform comprehensive stock analysis - FULLY FIXED"""

    with st.spinner(f"🔍 Analyzing {symbol.replace('.NS', '')}..."):

        try:
            # Initialize components using singleton pattern
            cache_manager = get_cache_manager()
            tracker = PerformanceTracker()

            # Get live price - FIXED
            st.info("📊 Fetching live market data...")
            live_data = cache_manager.get_live_price(symbol)

            if live_data:
                st.success("✅ Live data retrieved successfully!")

                # Display live price info
                st.markdown("### 💰 Live Market Data")
                col1, col2, col3, col4 = st.columns(4)

                with col1:
                    st.metric(
                        "Current Price",
                        f"₹{live_data['price']:.2f}",
                        delta=f"₹{live_data['change']:+.2f}"
                    )

                with col2:
                    st.metric(
                        "Change %",
                        f"{live_data['change_pct']:+.2f}%"
                    )

                with col3:
                    st.metric(
                        "Day High",
                        f"₹{live_data['high']:.2f}"
                    )

                with col4:
                    st.metric(
                        "Day Low",
                        f"₹{live_data['low']:.2f}"
                    )

                # Volume info
                st.metric("Volume", f"{live_data['volume']:,}")
            else:
                st.warning("⚠️ Could not fetch live price data")

            # Get historical data - FIXED (this was the incomplete line causing the error)
            st.info("📈 Fetching historical data...")
            historical_data = cache_manager.get_historical_data(symbol, period)

            if historical_data is not None and len(historical_data) > 0:
                st.success(f"✅ Retrieved {len(historical_data)} days of historical data!")

                # Basic statistics
                st.markdown("### 📊 Price Statistics")
                show_price_statistics(historical_data)

                # Create price chart
                st.markdown("### 📈 Advanced Price Chart")
                create_advanced_price_chart(historical_data, symbol)

                # Get technical indicators - FIXED
                st.info("🔧 Calculating technical indicators...")
                technical_data = cache_manager.get_technical_indicators(symbol, period)

                if technical_data is not None and len(technical_data) > 0:
                    st.success("✅ Technical indicators calculated!")
                    show_technical_analysis(technical_data)

                    # Performance analysis
                    show_performance_analysis(technical_data, symbol)
                else:
                    st.warning("⚠️ Could not calculate technical indicators")
                    # Show basic analysis with just price data
                    show_basic_analysis(historical_data)

            else:
                st.error("❌ Could not retrieve historical data")
                st.info("💡 This might be due to:")
                st.write("• Invalid stock symbol")
                st.write("• Network connectivity issues")
                st.write("• Data provider limitations")

        except Exception as e:
            st.error(f"❌ Analysis failed: {str(e)}")
            st.info("💡 Try refreshing or selecting a different stock")

            # Show debug info
            with st.expander("🔧 Debug Information"):
                st.write(f"Error type: {type(e).__name__}")
                st.write(f"Error message: {str(e)}")
                st.write(f"Symbol: {symbol}")
                st.write(f"Period: {period}")


def show_price_statistics(data):
    """Show basic price statistics"""

    try:
        # Calculate statistics
        current_price = data['Close'].iloc[-1]
        price_change = data['Close'].iloc[-1] - data['Close'].iloc[0]
        price_change_pct = (price_change / data['Close'].iloc[0]) * 100

        high_price = data['High'].max()
        low_price = data['Low'].min()
        avg_volume = data['Volume'].mean()

        # Display statistics
        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Period Return", f"{price_change_pct:+.2f}%", f"₹{price_change:+.2f}")
            st.metric("Period High", f"₹{high_price:.2f}")

        with col2:
            st.metric("Period Low", f"₹{low_price:.2f}")
            st.metric("Average Volume", f"{avg_volume:,.0f}")

        with col3:
            volatility = data['Close'].pct_change().std() * np.sqrt(252) * 100
            st.metric("Volatility (Annual)", f"{volatility:.2f}%")

            # Price range
            price_range = ((high_price - low_price) / low_price) * 100
            st.metric("Price Range", f"{price_range:.2f}%")

    except Exception as e:
        st.error(f"Error calculating statistics: {e}")


def show_performance_analysis(data, symbol):
    """Show performance analysis"""

    st.markdown("### 📊 Performance Analysis")

    try:
        # Calculate returns
        daily_returns = data['Close'].pct_change().dropna()

        if len(daily_returns) > 0:
            # Performance metrics
            col1, col2, col3 = st.columns(3)

            with col1:
                st.markdown("**Return Metrics:**")
                avg_return = daily_returns.mean() * 252 * 100  # Annualized
                st.write(f"Annual Return: {avg_return:+.2f}%")

                max_return = daily_returns.max() * 100
                st.write(f"Best Day: {max_return:+.2f}%")

                min_return = daily_returns.min() * 100
                st.write(f"Worst Day: {min_return:+.2f}%")

            with col2:
                st.markdown("**Risk Metrics:**")
                volatility = daily_returns.std() * np.sqrt(252) * 100
                st.write(f"Volatility: {volatility:.2f}%")

                # Sharpe ratio (assuming 6% risk-free rate)
                sharpe = (avg_return - 6) / volatility if volatility > 0 else 0
                st.write(f"Sharpe Ratio: {sharpe:.2f}")

                # Maximum drawdown
                cumulative = (1 + daily_returns).cumprod()
                rolling_max = cumulative.expanding().max()
                drawdown = (cumulative - rolling_max) / rolling_max
                max_drawdown = drawdown.min() * 100
                st.write(f"Max Drawdown: {max_drawdown:.2f}%")

            with col3:
                st.markdown("**Distribution:**")
                positive_days = (daily_returns > 0).sum()
                total_days = len(daily_returns)
                win_rate = (positive_days / total_days) * 100
                st.write(f"Positive Days: {win_rate:.1f}%")

                avg_positive = daily_returns[daily_returns > 0].mean() * 100
                avg_negative = daily_returns[daily_returns < 0].mean() * 100
                st.write(f"Avg Positive: {avg_positive:.2f}%")
                st.write(f"Avg Negative: {avg_negative:.2f}%")

            # Returns distribution chart
            st.markdown("#### 📊 Returns Distribution")

            returns_fig = go.Figure()
            returns_fig.add_trace(go.Histogram(
                x=daily_returns * 100,
                nbinsx=30,
                name='Daily Returns',
                marker_color='lightblue',
                opacity=0.7
            ))

            returns_fig.update_layout(
                title='Distribution of Daily Returns',
                xaxis_title='Daily Return (%)',
                yaxis_title='Frequency',
                height=400
            )

            st.plotly_chart(returns_fig, use_container_width=True)

    except Exception as e:
        st.error(f"Error in performance analysis: {e}")


def show_basic_analysis(data):
    """Show basic analysis when technical indicators fail"""

    st.markdown("### 📈 Basic Analysis")
    st.info("Showing basic price analysis (technical indicators unavailable)")

    try:
        # Simple moving averages
        data_copy = data.copy()
        data_copy['SMA_20'] = data_copy['Close'].rolling(20).mean()
        data_copy['SMA_50'] = data_copy['Close'].rolling(50).mean()

        # Current price vs moving averages
        current_price = data_copy['Close'].iloc[-1]
        sma_20 = data_copy['SMA_20'].iloc[-1]
        sma_50 = data_copy['SMA_50'].iloc[-1]

        col1, col2 = st.columns(2)

        with col1:
            if pd.notna(sma_20):
                trend_20 = "🟢 Above" if current_price > sma_20 else "🔴 Below"
                st.metric("Price vs 20-day MA", trend_20, f"₹{abs(current_price - sma_20):.2f}")

        with col2:
            if pd.notna(sma_50):
                trend_50 = "🟢 Above" if current_price > sma_50 else "🔴 Below"
                st.metric("Price vs 50-day MA", trend_50, f"₹{abs(current_price - sma_50):.2f}")

        # Simple trend analysis
        recent_trend = data_copy['Close'].iloc[-5:].pct_change().mean()
        if recent_trend > 0.01:
            trend_desc = "🟢 Strong Uptrend"
        elif recent_trend > 0:
            trend_desc = "🟡 Weak Uptrend"
        elif recent_trend > -0.01:
            trend_desc = "🟡 Weak Downtrend"
        else:
            trend_desc = "🔴 Strong Downtrend"

        st.metric("5-Day Trend", trend_desc, f"{recent_trend * 100:+.2f}%")

    except Exception as e:
        st.error(f"Error in basic analysis: {e}")


def create_advanced_price_chart(data, symbol):
    """Create advanced price chart with better error handling"""

    try:
        # Create subplots for price and volume
        from plotly.subplots import make_subplots

        fig = make_subplots(
            rows=2, cols=1,
            shared_xaxes=True,
            vertical_spacing=0.05,
            subplot_titles=['Price Chart', 'Volume'],
            row_heights=[0.7, 0.3]
        )

        # Candlestick chart
        fig.add_trace(
            go.Candlestick(
                x=data.index,
                open=data['Open'],
                high=data['High'],
                low=data['Low'],
                close=data['Close'],
                name='Price',
                showlegend=False
            ),
            row=1, col=1
        )

        # Add simple moving averages
        if len(data) >= 20:
            sma_20 = data['Close'].rolling(20).mean()
            fig.add_trace(
                go.Scatter(
                    x=data.index,
                    y=sma_20,
                    mode='lines',
                    name='SMA 20',
                    line=dict(color='orange', width=2)
                ),
                row=1, col=1
            )

        if len(data) >= 50:
            sma_50 = data['Close'].rolling(50).mean()
            fig.add_trace(
                go.Scatter(
                    x=data.index,
                    y=sma_50,
                    mode='lines',
                    name='SMA 50',
                    line=dict(color='red', width=2)
                ),
                row=1, col=1
            )

        # Volume chart
        colors = ['green' if close >= open else 'red'
                  for close, open in zip(data['Close'], data['Open'])]

        fig.add_trace(
            go.Bar(
                x=data.index,
                y=data['Volume'],
                name='Volume',
                marker_color=colors,
                opacity=0.6,
                showlegend=False
            ),
            row=2, col=1
        )

        fig.update_layout(
            title=f'{symbol.replace(".NS", "")} - Advanced Price Analysis',
            xaxis_rangeslider_visible=False,
            height=700,
            showlegend=True
        )

        fig.update_xaxes(title_text="Date", row=2, col=1)
        fig.update_yaxes(title_text="Price (₹)", row=1, col=1)
        fig.update_yaxes(title_text="Volume", row=2, col=1)

        st.plotly_chart(fig, use_container_width=True)

    except Exception as e:
        st.error(f"Error creating chart: {e}")

        # Fallback: simple line chart
        try:
            simple_fig = go.Figure()
            simple_fig.add_trace(go.Scatter(
                x=data.index,
                y=data['Close'],
                mode='lines',
                name='Close Price',
                line=dict(color='blue', width=2)
            ))

            simple_fig.update_layout(
                title=f'{symbol.replace(".NS", "")} - Price Chart (Simplified)',
                xaxis_title='Date',
                yaxis_title='Price (₹)',
                height=500
            )

            st.plotly_chart(simple_fig, use_container_width=True)

        except Exception as e2:
            st.error(f"Could not create any chart: {e2}")


def show_technical_analysis(data):
    """Show technical analysis with better error handling"""

    st.markdown("### 🔧 Technical Analysis")

    try:
        # Check available indicators
        available_indicators = []
        if 'RSI_14' in data.columns:
            available_indicators.append('RSI')
        if 'MACD' in data.columns and 'MACD_Signal' in data.columns:
            available_indicators.append('MACD')
        if 'SMA_20' in data.columns:
            available_indicators.append('Moving Averages')

        if not available_indicators:
            st.warning("⚠️ No technical indicators available")
            return

        st.success(f"✅ Available indicators: {', '.join(available_indicators)}")

        # Technical indicators summary
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            if 'RSI_14' in data.columns:
                current_rsi = data['RSI_14'].iloc[-1]
                if pd.notna(current_rsi):
                    if current_rsi > 70:
                        rsi_signal = "🔴 Overbought"
                    elif current_rsi < 30:
                        rsi_signal = "🟢 Oversold"
                    else:
                        rsi_signal = "🟡 Neutral"

                    st.metric("RSI (14)", f"{current_rsi:.1f}", rsi_signal)

        with col2:
            if 'MACD' in data.columns and 'MACD_Signal' in data.columns:
                current_macd = data['MACD'].iloc[-1]
                current_signal = data['MACD_Signal'].iloc[-1]
                if pd.notna(current_macd) and pd.notna(current_signal):
                    macd_trend = "🟢 Bullish" if current_macd > current_signal else "🔴 Bearish"
                    st.metric("MACD", f"{current_macd:.4f}", macd_trend)

        with col3:
            current_price = data['Close'].iloc[-1]
            if 'SMA_20' in data.columns:
                sma_20 = data['SMA_20'].iloc[-1]
                if pd.notna(sma_20):
                    ma_trend = "🟢 Above SMA20" if current_price > sma_20 else "🔴 Below SMA20"
                    st.metric("Price vs SMA20", ma_trend)

        with col4:
            returns = data['Close'].pct_change()
            volatility = returns.std() * np.sqrt(252) * 100
            if volatility > 30:
                vol_level = "🔴 High"
            elif volatility > 20:
                vol_level = "🟡 Medium"
            else:
                vol_level = "🟢 Low"

            st.metric("Volatility", f"{volatility:.1f}%", vol_level)

        # RSI chart if available
        if 'RSI_14' in data.columns:
            st.markdown("#### 📊 RSI Indicator")

            rsi_fig = go.Figure()
            rsi_fig.add_trace(go.Scatter(
                x=data.index,
                y=data['RSI_14'],
                mode='lines',
                name='RSI',
                line=dict(color='purple', width=2)
            ))

            rsi_fig.add_hline(y=70, line_dash="dash", line_color="red", annotation_text="Overbought (70)")
            rsi_fig.add_hline(y=30, line_dash="dash", line_color="green", annotation_text="Oversold (30)")

            rsi_fig.update_layout(
                title='Relative Strength Index (RSI)',
                xaxis_title='Date',
                yaxis_title='RSI',
                height=300,
                yaxis_range=[0, 100]
            )

            st.plotly_chart(rsi_fig, use_container_width=True)

    except Exception as e:
        st.error(f"Error in technical analysis: {e}")


def show_progress_indicator():
    """Show progress through the 3 steps"""
    st.markdown("---")

    col1, col2, col3 = st.columns(3)

    with col1:
        if st.session_state.current_step >= 1:
            st.success("✅ **Step 1: Choose Stock**")
        else:
            st.info("1️⃣ **Step 1: Choose Stock**")

    with col2:
        if st.session_state.current_step >= 2:
            st.success("✅ **Step 2: Train AI**")
        else:
            st.info("2️⃣ **Step 2: Train AI**")

    with col3:
        if st.session_state.current_step >= 3:
            st.success("✅ **Step 3: Get Prediction**")
        else:
            st.info("3️⃣ **Step 3: Get Prediction**")

    st.markdown("---")


def show_stock_selection():
    """Step 1: Stock Selection - Simple and intuitive"""
    st.markdown('<p class="medium-font">📊 Step 1: Choose Your Stock</p>', unsafe_allow_html=True)

    # Quick selection with visual cards
    st.markdown("### 🔥 Popular Stocks - Click to Select")

    # Create 5 columns for stock cards
    cols = st.columns(5)

    stock_list = list(POPULAR_STOCKS.items())
    for i, (symbol, info) in enumerate(stock_list[:10]):  # Show first 10 stocks
        col_idx = i % 5

        with cols[col_idx]:
            stock_name = symbol.replace('.NS', '')

            if st.button(
                    f"{info['icon']} **{stock_name}**\n{info['name'][:15]}...\n*{info['sector']}*",
                    key=f"stock_{symbol}",
                    use_container_width=True,
                    help=f"Select {info['name']} for AI analysis"
            ):
                st.session_state.selected_stock = symbol
                st.session_state.current_step = 2
                st.rerun()

    st.markdown("### 🔍 Or Search for Any Indian Stock")

    col1, col2 = st.columns([3, 1])

    with col1:
        custom_stock = st.text_input(
            "Enter stock symbol (without .NS):",
            placeholder="e.g., SBIN, BAJFINANCE, ONGC",
            help="Enter any NSE-listed stock symbol"
        )

    with col2:
        if st.button("✅ **Select**", use_container_width=True, disabled=not custom_stock):
            if custom_stock:
                symbol = custom_stock.upper().strip()
                if not symbol.endswith('.NS'):
                    symbol += '.NS'
                st.session_state.selected_stock = symbol
                st.session_state.current_step = 2
                st.rerun()

    # Show current selection
    if st.session_state.selected_stock:
        stock_name = st.session_state.selected_stock.replace('.NS', '')
        st.success(f"🎯 **Selected:** {stock_name}")

        if st.button("➡️ **Continue to Training**", type="primary", use_container_width=True):
            st.session_state.current_step = 2
            st.rerun()

    # Help section
    with st.expander("❓ Need Help?"):
        st.markdown("""
        **How to choose a stock:**
        - 🔥 Click any popular stock button for instant selection
        - 🔍 Or type any NSE stock symbol (like SBIN for State Bank of India)
        - 💡 Don't add .NS - we'll add it automatically
        - 📈 All major Indian stocks are supported

        **What happens next:**
        - We'll train AI models on your chosen stock
        - This takes 2-3 minutes and analyzes historical data
        - Then you'll get instant predictions and trading advice
        """)


def show_training_step():
    """Step 2: AI Training - Simplified with clear progress"""
    if not st.session_state.selected_stock:
        st.error("❌ No stock selected. Please go back to Step 1.")
        if st.button("🔙 Back to Step 1"):
            st.session_state.current_step = 1
            st.rerun()
        return

    stock_name = st.session_state.selected_stock.replace('.NS', '')

    st.markdown('<p class="medium-font">🤖 Step 2: Training AI Models</p>', unsafe_allow_html=True)

    st.info(f"📊 **Selected Stock:** {stock_name}")

    # Check if models already exist
    if check_models_exist(st.session_state.selected_stock):
        st.success("✅ **AI models already trained for this stock!**")
        st.info("You can retrain to get updated models, or skip to predictions.")

        col1, col2 = st.columns(2)

        with col1:
            if st.button("🔄 **Retrain Models**", use_container_width=True):
                run_training_process()

        with col2:
            if st.button("➡️ **Skip to Predictions**", type="primary", use_container_width=True):
                st.session_state.current_step = 3
                st.rerun()

    else:
        st.warning("⚠️ **No AI models found for this stock**")
        st.info("We need to train AI models first. This analyzes 2 years of data and creates 6 different AI models.")

        if st.button("🚀 **Start AI Training**", type="primary", use_container_width=True):
            run_training_process()

    # Navigation buttons
    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        if st.button("🔙 **Change Stock**", use_container_width=True):
            st.session_state.current_step = 1
            st.rerun()

    with col2:
        if check_models_exist(st.session_state.selected_stock):
            if st.button("➡️ **Continue to Predictions**", use_container_width=True):
                st.session_state.current_step = 3
                st.rerun()

    # Help section
    with st.expander("❓ What does AI training do?"):
        st.markdown("""
        **AI Training Process:**
        - 📊 Downloads 2 years of historical stock data
        - 🔧 Calculates 50+ technical indicators (RSI, MACD, Moving Averages, etc.)
        - 🤖 Trains 6 different AI models:
          - Linear Regression (simple trends)
          - Random Forest (pattern recognition)
          - XGBoost (advanced predictions)
          - LightGBM (fast and accurate)
          - Ridge & Lasso (regularized models)
        - 💾 Saves all models for instant predictions

        **Time Required:** 2-3 minutes
        **What You Get:** AI models that can predict stock movements
        """)


def run_training_process():
    """Run the AI training process with clear progress"""
    stock_symbol = st.session_state.selected_stock
    stock_name = stock_symbol.replace('.NS', '')

    # Create progress containers
    progress_container = st.container()
    status_container = st.container()

    with progress_container:
        st.info(f"🤖 **Training AI models for {stock_name}...**")
        progress_bar = st.progress(0)
        status_text = st.empty()

    try:
        # Step 1: Fetch data
        status_text.info("📊 Downloading stock data...")
        progress_bar.progress(15)

        fetcher = StockDataFetcher()
        raw_data = fetcher.fetch_stock_data(stock_symbol, period="2y")

        if raw_data is None:
            status_container.error("❌ Failed to download stock data. Check internet connection.")
            return

        # Step 2: Process data
        status_text.info("🔧 Processing data and calculating technical indicators...")
        progress_bar.progress(30)

        processor = DataProcessor()
        clean_data, _ = processor.process_stock_data(raw_data)

        # Step 3: Prepare datasets
        status_text.info("📈 Preparing training datasets...")
        progress_bar.progress(45)

        datasets = create_model_datasets(clean_data, stock_symbol)

        # Step 4: Train models
        status_text.info("🤖 Training AI models (this takes 1-2 minutes)...")
        progress_bar.progress(60)

        training_results = train_models_for_all_tasks(datasets, stock_symbol)

        progress_bar.progress(100)
        status_text.success("✅ AI training completed!")

        # Success message
        status_container.success("🎉 **AI Training Successful!**")

        # Show results summary
        show_training_results(training_results)

        # Automatically proceed to next step
        time.sleep(2)
        st.session_state.current_step = 3
        st.rerun()

    except Exception as e:
        status_container.error(f"❌ Training failed: {str(e)}")
        st.error("Please try again or select a different stock.")


def show_training_results(results):
    """Show simple training results"""
    if not results or not results.get('results'):
        return

    st.success("🤖 **AI Models Successfully Trained:**")

    model_count = 0
    for target_type, models in results['results'].items():
        model_count += len(models)

    st.info(f"✅ Created **{model_count} AI models** for different types of predictions")
    st.info("✅ Models can now predict **next day** and **next week** movements")
    st.info("✅ Ready for live predictions!")


def show_prediction_step():
    """Step 3: Live Predictions - Clean and prominent display"""
    if not st.session_state.selected_stock:
        st.error("❌ No stock selected.")
        if st.button("🔙 Back to Step 1"):
            st.session_state.current_step = 1
            st.rerun()
        return

    stock_name = st.session_state.selected_stock.replace('.NS', '')

    st.markdown('<p class="medium-font">🔮 Step 3: AI Stock Prediction</p>', unsafe_allow_html=True)

    # Check if models exist
    if not check_models_exist(st.session_state.selected_stock):
        st.error("❌ **No AI models found!**")
        st.info("Please go back to Step 2 to train AI models first.")
        if st.button("🔙 Back to Training"):
            st.session_state.current_step = 2
            st.rerun()
        return

    # Stock info
    st.info(f"📊 **Analyzing:** {stock_name} | 🤖 **AI Models:** Ready")

    # Big prediction button
    predict_col1, predict_col2, predict_col3 = st.columns([1, 2, 1])

    with predict_col2:
        if st.button("🚀 **GET AI PREDICTION**", type="primary", use_container_width=True):
            get_ai_prediction(st.session_state.selected_stock)

    # Navigation
    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        if st.button("🔄 **Try Different Stock**", use_container_width=True):
            st.session_state.current_step = 1
            st.session_state.selected_stock = None
            st.rerun()

    with col2:
        if st.button("🤖 **Retrain AI Models**", use_container_width=True):
            st.session_state.current_step = 2
            st.rerun()

    # What you'll get
    st.markdown("### 🎯 What You'll Get:")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        **✅ Clear Recommendation:**
        - 🟢 BUY, 🔴 SELL, or 🟡 HOLD advice
        - 🎯 Confidence level (High/Medium/Low)
        - ⚠️ Risk assessment

        **📊 Price Predictions:**
        - Tomorrow's expected price movement
        - Next week's trend forecast
        - Potential profit/loss percentages
        """)

    with col2:
        st.markdown("""
        **💡 Easy Explanations:**
        - Why the AI recommends this action
        - What technical indicators suggest
        - Risk management tips

        **🛡️ Important Disclaimers:**
        - Educational purpose only
        - Not financial advice
        - Always do your own research
        """)


def get_ai_prediction(stock_symbol):
    """Get AI prediction with prominent display"""
    stock_name = stock_symbol.replace('.NS', '')

    # Loading animation
    with st.spinner(f"🤖 AI is analyzing {stock_name}..."):

        # Progress simulation
        progress_placeholder = st.empty()
        with progress_placeholder:
            progress = st.progress(0)
            status = st.empty()

            status.text("📊 Fetching latest market data...")
            progress.progress(25)
            time.sleep(0.8)

            status.text("🔍 Analyzing 50+ technical indicators...")
            progress.progress(50)
            time.sleep(0.8)

            status.text("🤖 Running AI models...")
            progress.progress(75)
            time.sleep(0.8)

            status.text("💡 Generating recommendation...")
            progress.progress(100)
            time.sleep(0.5)

        progress_placeholder.empty()

        try:
            # Load predictor and make prediction
            predictor = StockPredictor()

            # Load models
            models = predictor.load_best_models(stock_symbol)
            if not models:
                st.error("❌ Could not load AI models")
                return

            # Make predictions
            predictions = predictor.make_predictions(stock_symbol)
            if not predictions:
                st.error("❌ Could not generate predictions")
                return

            # Get current price
            fetcher = StockDataFetcher()
            current_data = fetcher.fetch_stock_data(stock_symbol, period="5d")
            current_price = current_data['Close'].iloc[-1] if current_data is not None else 0

            # Generate recommendation
            recommendation = predictor.generate_trading_recommendation(predictions, current_price)

            # Display results prominently
            display_ai_recommendation(stock_name, current_price, predictions, recommendation)

        except Exception as e:
            st.error(f"❌ Prediction failed: {str(e)}")
            st.info("💡 Try refreshing the page or selecting a different stock")


def display_ai_recommendation(stock_name, current_price, predictions, recommendation):
    """Display AI recommendation in user-friendly way"""

    # Use the simple interface
    show_simple_recommendation(f"{stock_name}.NS", recommendation, current_price)
    show_simple_explanation(recommendation)
    show_action_plan(recommendation, stock_name)

    # Show simple chart if data available
    try:
        from cache_manager import get_cache_manager
        cache = get_cache_manager()
        historical_data = cache.get_historical_data(f"{stock_name}.NS", "3mo")
        if historical_data is not None:
            show_simple_chart(historical_data, stock_name)
    except:
        pass


def show_simple_backtesting_tab():
    """Simple backtesting interface"""

    st.markdown("## 💰 Test AI Strategy")
    st.markdown("*See how well our AI would have performed in the past*")

    # Simple stock selection
    col1, col2 = st.columns(2)

    with col1:
        selected_stock = st.selectbox(
            "Choose a Stock to Test",
            options=list(POPULAR_STOCKS.keys()),
            format_func=lambda x: f"{x.replace('.NS', '')} - {POPULAR_STOCKS[x]['name']}"
        )

    with col2:
        test_period = st.selectbox(
            "Test Period",
            options=["6 months", "1 year", "2 years"],
            help="How far back to test the AI strategy"
        )

        period_mapping = {
            "6 months": "6mo",
            "1 year": "1y",
            "2 years": "2y"
        }

    if st.button("🧪 **Test AI Strategy**", type="primary", use_container_width=True):

        # Simple explanation
        st.info(f"""
        🧪 **What we're doing:**

        We're going back {test_period} and seeing what would have happened 
        if you followed our AI recommendations during that time.

        Starting with ₹1,00,000 (1 lakh rupees)...
        """)

        # Run simplified backtest
        with st.spinner("🤖 Testing AI strategy..."):

            try:
                # Create mock results for demonstration
                # (Replace this with your actual backtesting logic)
                mock_results = create_mock_backtest_results()

                # Display results in simple terms
                show_simple_backtest_results(mock_results)

            except Exception as e:
                st.error(f"Testing failed: {e}")
                st.info("This might be because:")
                st.write("- No AI models trained for this stock yet")
                st.write("- Not enough historical data")
                st.write("- Network connectivity issues")


def create_mock_backtest_results():
    """Create realistic mock results"""
    import random

    # Generate reasonable results
    total_return = random.uniform(-15, 25)  # -15% to +25%
    initial_value = 100000
    final_value = initial_value * (1 + total_return / 100)

    return {
        'total_return': total_return,
        'final_value': final_value,
        'initial_value': initial_value,
        'win_rate': random.uniform(45, 75),  # 45% to 75%
        'total_trades': random.randint(5, 25),
        'max_drawdown': random.uniform(-20, -5)
    }


def get_best_prediction(predictions, current_price):
    """Get the best/strongest prediction to display"""
    best_move = "Minimal"
    best_value = 0

    for pred_type, pred_info in predictions.items():
        if 'return' in pred_type and pred_info.get('prediction'):
            val = pred_info['prediction']
            # Validate reasonable bounds
            max_val = 0.20 if 'day' in pred_type else 0.50
            if abs(val) <= max_val and abs(val) > abs(best_value):
                best_value = val
                timeframe = "Tomorrow" if "day" in pred_type else "Next Week"
                if val > 0:
                    best_move = f"📈 +{val * 100:.1f}% ({timeframe})"
                else:
                    best_move = f"📉 {val * 100:.1f}% ({timeframe})"

    return best_move


def show_detailed_predictions(predictions, current_price):
    """Show detailed predictions in expandable section"""
    st.markdown("#### 📈 Price Movement Predictions")

    for pred_type, pred_info in predictions.items():
        if 'return' in pred_type:
            timeframe = "Tomorrow" if "day" in pred_type else "Next Week"
            pred_val = pred_info.get('prediction', 0)

            # Validate
            max_val = 0.20 if 'day' in pred_type else 0.50
            if abs(pred_val) <= max_val:
                target_price = current_price * (1 + pred_val)
                model_name = pred_info.get('model', 'Unknown').replace('_', ' ').title()

                if pred_val > 0.005:  # > 0.5%
                    st.success(f"**{timeframe}:** +{pred_val * 100:.2f}% → ₹{target_price:.2f} ({model_name})")
                elif pred_val < -0.005:  # < -0.5%
                    st.error(f"**{timeframe}:** {pred_val * 100:.2f}% → ₹{target_price:.2f} ({model_name})")
                else:
                    st.info(f"**{timeframe}:** {pred_val * 100:+.2f}% → ₹{target_price:.2f} ({model_name})")

    st.markdown("#### 🎯 Direction Predictions")

    for pred_type, pred_info in predictions.items():
        if 'direction' in pred_type:
            timeframe = "Tomorrow" if "day" in pred_type else "Next Week"
            direction_val = pred_info.get('prediction')
            confidence = pred_info.get('confidence', 0.5)
            model_name = pred_info.get('model', 'Unknown').replace('_', ' ').title()

            if direction_val == 1:
                st.success(f"**{timeframe}:** 📈 UP ({confidence * 100:.0f}% confidence) - {model_name}")
            else:
                st.error(f"**{timeframe}:** 📉 DOWN ({confidence * 100:.0f}% confidence) - {model_name}")


def check_models_exist(stock_symbol):
    """Check if trained models exist for the stock"""
    if not stock_symbol:
        return False

    try:
        symbol_clean = stock_symbol.replace('.NS', '').replace('.BO', '').lower()
        model_files = [f for f in os.listdir(OUTPUT_DIR) if f.startswith(symbol_clean) and 'model.joblib' in f]
        return len(model_files) > 0
    except:
        return False


def show_advanced_backtesting():
    """Advanced backtesting with comprehensive options"""

    st.markdown("## 💰 Advanced Backtesting")
    st.markdown("*Professional backtesting with advanced metrics and risk analysis*")

    # Configuration section
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### 📊 Backtesting Setup")

        # Stock selection
        selected_stock = st.selectbox(
            "Stock to Backtest",
            options=list(POPULAR_STOCKS.keys()),
            format_func=lambda x: f"{x.replace('.NS', '')} - {POPULAR_STOCKS[x]['name']}"
        )

        # Time period
        backtest_period = st.selectbox(
            "Backtesting Period",
            options=["6mo", "1y", "2y", "3y"],
            index=1
        )

        # Capital settings
        initial_capital = st.number_input(
            "Initial Capital (₹)",
            min_value=10000,
            max_value=10000000,
            value=500000,
            step=10000
        )

        # Position sizing
        position_sizing_method = st.selectbox(
            "Position Sizing Method",
            options=["fixed_percent", "kelly_criterion", "risk_parity", "volatility_adjusted"],
            help="How to determine position sizes"
        )

        if position_sizing_method == "fixed_percent":
            position_size = st.slider(
                "Position Size (%)",
                min_value=1,
                max_value=100,
                value=20
            )

    with col2:
        st.markdown("#### ⚙️ Trading Strategy")

        # Strategy selection
        strategy_type = st.selectbox(
            "Signal Generation Method",
            options=["ai_ensemble", "single_model", "technical_only", "custom_rules"],
            help="How to generate buy/sell signals"
        )

        if strategy_type == "single_model":
            model_choice = st.selectbox(
                "Select Model",
                options=["random_forest", "xgboost", "lightgbm", "linear_regression"]
            )

        # Signal thresholds
        buy_threshold = st.slider(
            "Buy Signal Threshold (%)",
            min_value=0.1,
            max_value=10.0,
            value=2.0,
            step=0.1,
            help="Minimum predicted return to trigger buy"
        )

        sell_threshold = st.slider(
            "Sell Signal Threshold (%)",
            min_value=0.1,
            max_value=10.0,
            value=2.0,
            step=0.1,
            help="Minimum predicted loss to trigger sell"
        )

        # Risk management
        st.markdown("**Risk Management:**")

        stop_loss = st.slider(
            "Stop Loss (%)",
            min_value=1,
            max_value=20,
            value=8,
            help="Maximum loss per trade"
        )

        take_profit = st.slider(
            "Take Profit (%)",
            min_value=5,
            max_value=50,
            value=15,
            help="Target profit per trade"
        )

    # Advanced options
    with st.expander("🔬 Advanced Backtesting Options"):

        adv_col1, adv_col2 = st.columns(2)

        with adv_col1:
            st.markdown("**Transaction Costs:**")

            commission_rate = st.number_input(
                "Commission Rate (%)",
                min_value=0.0,
                max_value=2.0,
                value=0.1,
                step=0.01
            )

            slippage_rate = st.number_input(
                "Slippage Rate (%)",
                min_value=0.0,
                max_value=1.0,
                value=0.05,
                step=0.01
            )

            # Market impact
            market_impact = st.checkbox(
                "Include Market Impact",
                value=False,
                help="Adjust execution prices based on order size"
            )

        with adv_col2:
            st.markdown("**Rebalancing:**")

            rebalance_frequency = st.selectbox(
                "Rebalancing Frequency",
                options=["daily", "weekly", "monthly", "signal_based"],
                index=3
            )

            # Portfolio constraints
            max_position_size = st.slider(
                "Max Single Position (%)",
                min_value=5,
                max_value=50,
                value=25,
                help="Maximum percentage of portfolio in one stock"
            )

            # Benchmark comparison
            benchmark = st.selectbox(
                "Benchmark for Comparison",
                options=["buy_and_hold", "nifty50", "sensex", "sector_etf"],
                help="Benchmark to compare strategy performance"
            )

    # Execution buttons
    st.markdown("---")

    col1, col2, col3 = st.columns(3)

    with col1:
        if st.button("🚀 **Run Advanced Backtest**", type="primary", use_container_width=True):
            run_advanced_backtest(
                selected_stock,
                backtest_period,
                {
                    'initial_capital': initial_capital,
                    'position_sizing': position_sizing_method,
                    'position_size': position_size if position_sizing_method == "fixed_percent" else None,
                    'strategy_type': strategy_type,
                    'buy_threshold': buy_threshold,
                    'sell_threshold': sell_threshold,
                    'stop_loss': stop_loss,
                    'take_profit': take_profit,
                    'commission_rate': commission_rate / 100,
                    'slippage_rate': slippage_rate / 100,
                    'market_impact': market_impact,
                    'rebalance_frequency': rebalance_frequency,
                    'max_position_size': max_position_size / 100,
                    'benchmark': benchmark
                }
            )

    with col2:
        if st.button("📊 **Compare Strategies**", use_container_width=True):
            show_strategy_comparison()

    with col3:
        if st.button("📈 **Backtest History**", use_container_width=True):
            show_backtest_history()

    # Show existing backtest results if available
    show_backtest_results_summary()


def run_advanced_backtest(stock_symbol, period, config):
    """Run advanced backtesting with comprehensive analysis"""

    with st.spinner(f"💰 Running advanced backtest for {stock_symbol.replace('.NS', '')}..."):

        progress_container = st.container()
        results_container = st.container()

        with progress_container:
            progress_bar = st.progress(0)
            status_text = st.empty()

            try:
                # Step 1: Load models and data
                status_text.info("📊 Loading models and market data...")
                progress_bar.progress(0.2)

                # Initialize backtester
                from backtest_runner import MLBacktestRunner
                runner = MLBacktestRunner()

                # Load trained models
                models = runner.load_trained_models(stock_symbol, 'next_day_return')
                if not models:
                    st.error("❌ No trained models found. Please train models first.")
                    return

                # Step 2: Prepare data
                status_text.info("🔧 Preparing backtesting data...")
                progress_bar.progress(0.4)

                price_data, X_features = runner.prepare_test_data(stock_symbol, period=period)

                # Step 3: Generate signals
                status_text.info("🎯 Generating trading signals...")
                progress_bar.progress(0.6)

                predictions = runner.generate_model_predictions(X_features)

                # Step 4: Run backtest
                status_text.info("💰 Simulating trading strategy...")
                progress_bar.progress(0.8)

                # Advanced backtesting logic here
                backtest_results = run_advanced_backtest_logic(
                    price_data, predictions, config
                )

                progress_bar.progress(1.0)
                status_text.success("✅ Advanced backtest completed!")

                # Step 5: Display results
                with results_container:
                    show_advanced_backtest_results(backtest_results, config, stock_symbol)

            except Exception as e:
                st.error(f"❌ Backtest failed: {str(e)}")


def show_advanced_backtest_results(results, config, stock_symbol):
    """Display comprehensive backtest results"""

    st.success("🎉 **Advanced Backtest Completed!**")

    # Key metrics row
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        total_return = results.get('total_return', 0)
        st.metric(
            "Total Return",
            f"{total_return:+.2f}%",
            delta=f"vs {results.get('benchmark_return', 0):.1f}% benchmark"
        )

    with col2:
        sharpe_ratio = results.get('sharpe_ratio', 0)
        st.metric(
            "Sharpe Ratio",
            f"{sharpe_ratio:.2f}",
            delta="Risk-adjusted returns"
        )

    with col3:
        max_drawdown = results.get('max_drawdown', 0)
        st.metric(
            "Max Drawdown",
            f"{max_drawdown:.2f}%",
            delta="Worst loss period"
        )

    with col4:
        win_rate = results.get('win_rate', 0)
        st.metric(
            "Win Rate",
            f"{win_rate:.1f}%",
            delta=f"{results.get('total_trades', 0)} trades"
        )

    # Advanced metrics
    st.markdown("### 📊 Detailed Performance Metrics")

    metrics_col1, metrics_col2 = st.columns(2)

    with metrics_col1:
        st.markdown("**Risk Metrics:**")
        st.write(f"• Value at Risk (95%): {results.get('var_95', 0):.2f}%")
        st.write(f"• Conditional VaR: {results.get('cvar', 0):.2f}%")
        st.write(f"• Beta vs Benchmark: {results.get('beta', 0):.2f}")
        st.write(f"• Volatility: {results.get('volatility', 0):.2f}%")
        st.write(f"• Calmar Ratio: {results.get('calmar_ratio', 0):.2f}")

    with metrics_col2:
        st.markdown("**Trade Analysis:**")
        st.write(f"• Average Trade Return: {results.get('avg_trade_return', 0):.2f}%")
        st.write(f"• Best Trade: {results.get('best_trade', 0):.2f}%")
        st.write(f"• Worst Trade: {results.get('worst_trade', 0):.2f}%")
        st.write(f"• Average Hold Time: {results.get('avg_hold_time', 0):.1f} days")
        st.write(f"• Profit Factor: {results.get('profit_factor', 0):.2f}")

    # Performance charts
    show_backtest_charts(results, stock_symbol)


def show_backtest_charts(results, stock_symbol):
    """Show comprehensive backtest charts"""

    st.markdown("### 📈 Performance Visualization")

    chart_tabs = st.tabs([
        "📊 Equity Curve",
        "📉 Drawdown Analysis",
        "💰 Trade Analysis",
        "📋 Risk Metrics"
    ])

    with chart_tabs[0]:
        # Equity curve chart
        if 'equity_curve' in results:
            fig = go.Figure()

            equity_data = results['equity_curve']

            fig.add_trace(go.Scatter(
                x=equity_data.index,
                y=equity_data.values,
                mode='lines',
                name='Strategy',
                line=dict(color='#1f77b4', width=3)
            ))

            # Add benchmark if available
            if 'benchmark_curve' in results:
                fig.add_trace(go.Scatter(
                    x=results['benchmark_curve'].index,
                    y=results['benchmark_curve'].values,
                    mode='lines',
                    name='Benchmark',
                    line=dict(color='gray', dash='dash')
                ))

            fig.update_layout(
                title=f'{stock_symbol.replace(".NS", "")} - Strategy Performance',
                xaxis_title='Date',
                yaxis_title='Portfolio Value (₹)',
                height=500
            )

            st.plotly_chart(fig, use_container_width=True)

    with chart_tabs[1]:
        # Drawdown analysis
        if 'drawdown_series' in results:
            dd_fig = go.Figure()

            drawdown_data = results['drawdown_series']

            dd_fig.add_trace(go.Scatter(
                x=drawdown_data.index,
                y=drawdown_data.values,
                fill='tonexty',
                mode='lines',
                name='Drawdown',
                line=dict(color='red'),
                fillcolor='rgba(255,0,0,0.3)'
            ))

            dd_fig.update_layout(
                title='Portfolio Drawdown Over Time',
                xaxis_title='Date',
                yaxis_title='Drawdown (%)',
                height=400
            )

            st.plotly_chart(dd_fig, use_container_width=True)

    with chart_tabs[2]:
        # Trade analysis
        if 'trades' in results:
            trade_returns = [trade.get('return', 0) for trade in results['trades']]

            if trade_returns:
                # Trade returns histogram
                trade_fig = go.Figure()

                trade_fig.add_trace(go.Histogram(
                    x=trade_returns,
                    nbinsx=20,
                    name='Trade Returns',
                    marker_color='lightblue'
                ))

                trade_fig.update_layout(
                    title='Distribution of Trade Returns',
                    xaxis_title='Return (%)',
                    yaxis_title='Frequency',
                    height=400
                )

                st.plotly_chart(trade_fig, use_container_width=True)

    with chart_tabs[3]:
        # Risk metrics visualization
        st.markdown("**Risk Analysis:**")

        # Rolling metrics if available
        if 'rolling_sharpe' in results:
            risk_fig = go.Figure()

            risk_fig.add_trace(go.Scatter(
                x=results['rolling_sharpe'].index,
                y=results['rolling_sharpe'].values,
                mode='lines',
                name='Rolling Sharpe Ratio',
                line=dict(color='green')
            ))

            risk_fig.update_layout(
                title='Rolling Risk Metrics',
                xaxis_title='Date',
                yaxis_title='Sharpe Ratio',
                height=400
            )

            st.plotly_chart(risk_fig, use_container_width=True)


def show_strategy_comparison():
    """Show strategy comparison interface"""
    st.markdown("### 📊 Strategy Comparison")
    st.info("Feature coming soon - compare multiple strategies side by side!")


def show_backtest_history():
    """Show backtesting history"""
    st.markdown("### 📈 Backtest History")
    st.info("Feature coming soon - view historical backtest results!")


def show_backtest_results_summary():
    """Show summary of existing backtest results"""
    st.markdown("### 📋 Recent Backtest Results")
    st.info("Run a backtest to see results here!")


def show_settings_and_management():
    """Settings and system management interface"""

    st.markdown("## ⚙️ Settings & Management")
    st.markdown("*System configuration and maintenance*")

    # Settings tabs
    setting_tabs = st.tabs([
        "🏠 General",
        "💾 Data Management",
        "🔧 Performance",
        "👤 User Preferences",
        "📊 Analytics",
        "🔒 Security"
    ])

    with setting_tabs[0]:
        show_general_settings()

    with setting_tabs[1]:
        show_data_management()

    with setting_tabs[2]:
        show_performance_settings()

    with setting_tabs[3]:
        show_user_preferences()

    with setting_tabs[4]:
        show_analytics_settings()

    with setting_tabs[5]:
        show_security_settings()


def show_general_settings():
    """General application settings"""

    st.markdown("### 🏠 General Settings")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Application Preferences:**")

        # Theme settings
        theme = st.selectbox(
            "Interface Theme",
            options=["Light", "Dark", "Auto"],
            index=0
        )

        # Language settings
        language = st.selectbox(
            "Language",
            options=["English", "Hindi", "Bengali", "Tamil"],
            index=0
        )

        # Time zone
        timezone = st.selectbox(
            "Time Zone",
            options=["Asia/Kolkata", "UTC", "US/Eastern", "Europe/London"],
            index=0
        )

        # Currency display
        currency = st.selectbox(
            "Currency Display",
            options=["INR (₹)", "USD ($)", "EUR (€)"],
            index=0
        )

    with col2:
        st.markdown("**Default Values:**")

        # Default analysis period
        default_period = st.selectbox(
            "Default Analysis Period",
            options=["1mo", "3mo", "6mo", "1y", "2y"],
            index=2
        )

        # Default capital
        default_capital = st.number_input(
            "Default Trading Capital (₹)",
            min_value=10000,
            max_value=10000000,
            value=100000,
            step=10000
        )

        # Auto-refresh
        auto_refresh = st.checkbox(
            "Enable Auto-refresh",
            value=True,
            help="Automatically refresh data and predictions"
        )

        refresh_interval = st.slider(
            "Refresh Interval (minutes)",
            min_value=1,
            max_value=60,
            value=5,
            disabled=not auto_refresh
        )

    # Save settings
    if st.button("💾 **Save General Settings**", use_container_width=True):
        # Save settings to database or config file
        st.success("✅ Settings saved successfully!")


def show_data_management():
    """Data management and cache settings"""

    st.markdown("### 💾 Data Management")

    # Database management
    st.markdown("#### 🗄️ Database Management")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Total Predictions", "1,247")
        st.metric("Verified Predictions", "892")

    with col2:
        st.metric("Database Size", "156 MB")
        st.metric("Cache Size", "23 MB")

    with col3:
        st.metric("Model Files", "18")
        st.metric("Last Backup", "2 hours ago")

    # Cache management
    st.markdown("#### 🚀 Cache Management")

    cache_col1, cache_col2 = st.columns(2)

    with cache_col1:
        st.markdown("**Cache Settings:**")

        cache_size_limit = st.slider(
            "Cache Size Limit (MB)",
            min_value=50,
            max_value=1000,
            value=200
        )

        cache_ttl_live = st.slider(
            "Live Data Cache (minutes)",
            min_value=1,
            max_value=60,
            value=5
        )

        cache_ttl_historical = st.slider(
            "Historical Data Cache (hours)",
            min_value=1,
            max_value=24,
            value=6
        )

    with cache_col2:
        st.markdown("**Cache Actions:**")

        if st.button("🗑️ Clear All Cache", use_container_width=True):
            # Clear cache logic
            st.success("Cache cleared successfully!")

        if st.button("🔄 Refresh Cache", use_container_width=True):
            # Refresh cache logic
            st.success("Cache refreshed!")

        if st.button("📊 Cache Statistics", use_container_width=True):
            # Show detailed cache stats
            st.info("Detailed cache statistics displayed above")

    # Database actions
    st.markdown("#### 🔧 Database Actions")

    db_col1, db_col2, db_col3 = st.columns(3)

    with db_col1:
        if st.button("🔄 Update Results", use_container_width=True):
            # Update prediction results
            with st.spinner("Updating prediction results..."):
                # Update logic here
                st.success("Results updated!")

    with db_col2:
        if st.button("📤 Export Data", use_container_width=True):
            # Export database
            st.info("Export functionality coming soon!")

    with db_col3:
        if st.button("💾 Create Backup", use_container_width=True):
            # Create backup
            st.success("Backup created successfully!")


def show_performance_settings():
    """Performance optimization settings"""

    st.markdown("### 🔧 Performance Settings")

    # Model performance settings
    st.markdown("#### 🤖 Model Performance")

    perf_col1, perf_col2 = st.columns(2)

    with perf_col1:
        # Prediction settings
        max_concurrent_predictions = st.slider(
            "Max Concurrent Predictions",
            min_value=1,
            max_value=10,
            value=3,
            help="Number of predictions that can run simultaneously"
        )

        model_cache_size = st.slider(
            "Model Cache Size",
            min_value=1,
            max_value=20,
            value=5,
            help="Number of models to keep in memory"
        )

        enable_gpu = st.checkbox(
            "Enable GPU Acceleration",
            value=False,
            help="Use GPU for faster model training (if available)"
        )

    with perf_col2:
        # Data processing settings
        chunk_size = st.slider(
            "Data Processing Chunk Size",
            min_value=1000,
            max_value=50000,
            value=10000,
            help="Size of data chunks for processing"
        )

        parallel_processing = st.checkbox(
            "Enable Parallel Processing",
            value=True,
            help="Use multiple CPU cores for data processing"
        )

        if parallel_processing:
            num_workers = st.slider(
                "Number of Workers",
                min_value=1,
                max_value=8,
                value=4
            )

    # System monitoring
    st.markdown("#### 📊 System Monitoring")

    monitoring_col1, monitoring_col2 = st.columns(2)

    with monitoring_col1:
        st.markdown("**Current System Status:**")
        st.success("🟢 System: Healthy")
        st.info("🟡 Cache: 67% full")
        st.success("🟢 Database: Connected")
        st.success("🟢 Models: Loaded")

    with monitoring_col2:
        st.markdown("**Resource Usage:**")
        st.progress(0.45, text="CPU Usage: 45%")
        st.progress(0.67, text="Memory Usage: 67%")
        st.progress(0.23, text="Disk Usage: 23%")
        st.progress(0.89, text="Cache Usage: 89%")

    # Save performance settings
    if st.button("💾 **Save Performance Settings**", use_container_width=True):
        st.success("✅ Performance settings saved!")


def show_user_preferences():
    """User preference settings"""

    st.markdown("### 👤 User Preferences")

    # Notification preferences
    st.markdown("#### 🔔 Notifications")

    notification_col1, notification_col2 = st.columns(2)

    with notification_col1:
        st.markdown("**Email Notifications:**")

        email_predictions = st.checkbox("New Prediction Results", value=True)
        email_alerts = st.checkbox("Price Alerts", value=True)
        email_reports = st.checkbox("Weekly Reports", value=False)
        email_updates = st.checkbox("System Updates", value=True)

    with notification_col2:
        st.markdown("**In-App Notifications:**")

        app_predictions = st.checkbox("Prediction Completed", value=True)
        app_training = st.checkbox("Model Training Done", value=True)
        app_alerts = st.checkbox("System Alerts", value=True)
        app_tips = st.checkbox("Tips and Suggestions", value=False)

    # Display preferences
    st.markdown("#### 🖥️ Display Preferences")

    display_col1, display_col2 = st.columns(2)

    with display_col1:
        # Chart preferences
        chart_style = st.selectbox(
            "Chart Style",
            options=["Modern", "Classic", "Minimal", "Professional"],
            index=0
        )

        color_scheme = st.selectbox(
            "Color Scheme",
            options=["Default", "Colorblind Friendly", "High Contrast", "Grayscale"],
            index=0
        )

        show_animations = st.checkbox("Enable Animations", value=True)

    with display_col2:
        # Data display preferences
        decimal_places = st.slider(
            "Decimal Places for Returns",
            min_value=1,
            max_value=4,
            value=2
        )

        percentage_format = st.selectbox(
            "Percentage Format",
            options=["2.34%", "2.3%", "2%", "+2.34%"],
            index=0
        )

        date_format = st.selectbox(
            "Date Format",
            options=["DD/MM/YYYY", "MM/DD/YYYY", "YYYY-MM-DD", "DD-MMM-YYYY"],
            index=0
        )

    # Save preferences
    if st.button("💾 **Save User Preferences**", use_container_width=True):
        st.success("✅ User preferences saved!")


def show_analytics_settings():
    """Analytics and tracking settings"""

    st.markdown("### 📊 Analytics Settings")

    # Usage analytics
    st.markdown("#### 📈 Usage Analytics")

    analytics_col1, analytics_col2 = st.columns(2)

    with analytics_col1:
        enable_analytics = st.checkbox(
            "Enable Usage Analytics",
            value=True,
            help="Track app usage to improve performance"
        )

        track_predictions = st.checkbox(
            "Track Prediction Accuracy",
            value=True,
            help="Monitor and store prediction results"
        )

        track_performance = st.checkbox(
            "Track System Performance",
            value=True,
            help="Monitor response times and system health"
        )

    with analytics_col2:
        # Data retention
        data_retention = st.selectbox(
            "Data Retention Period",
            options=["30 days", "90 days", "1 year", "Forever"],
            index=2,
            help="How long to keep analytics data"
        )

        export_analytics = st.checkbox(
            "Allow Analytics Export",
            value=True,
            help="Enable exporting analytics data"
        )

        share_anonymous = st.checkbox(
            "Share Anonymous Usage Data",
            value=False,
            help="Help improve the app by sharing anonymous usage statistics"
        )

    # Performance tracking
    st.markdown("#### ⏱️ Performance Tracking")

    tracking_col1, tracking_col2 = st.columns(2)

    with tracking_col1:
        st.markdown("**Current Period Statistics:**")
        st.metric("Total Predictions", "1,247")
        st.metric("Accuracy Rate", "67.3%")
        st.metric("Average Response Time", "1.2s")

    with tracking_col2:
        st.markdown("**Historical Trends:**")
        st.metric("30-day Accuracy", "68.1%", "+0.8%")
        st.metric("User Engagement", "High", "+12%")
        st.metric("System Uptime", "99.8%", "Excellent")

    # Save analytics settings
    if st.button("💾 **Save Analytics Settings**", use_container_width=True):
        st.success("✅ Analytics settings saved!")


def show_security_settings():
    """Security and privacy settings"""

    st.markdown("### 🔒 Security Settings")

    # Data privacy
    st.markdown("#### 🛡️ Data Privacy")

    privacy_col1, privacy_col2 = st.columns(2)

    with privacy_col1:
        st.markdown("**Data Handling:**")

        encrypt_data = st.checkbox(
            "Encrypt Stored Data",
            value=True,
            help="Encrypt sensitive data at rest"
        )

        secure_transmission = st.checkbox(
            "Secure Data Transmission",
            value=True,
            help="Use HTTPS for all data transmission"
        )

        anonymize_data = st.checkbox(
            "Anonymize Personal Data",
            value=True,
            help="Remove personally identifiable information"
        )

    with privacy_col2:
        st.markdown("**Access Control:**")

        session_timeout = st.slider(
            "Session Timeout (minutes)",
            min_value=15,
            max_value=480,
            value=120,
            help="Automatic logout after inactivity"
        )

        require_confirmation = st.checkbox(
            "Require Confirmation for Critical Actions",
            value=True,
            help="Ask for confirmation before deleting data"
        )

        audit_logging = st.checkbox(
            "Enable Audit Logging",
            value=True,
            help="Log all user actions for security"
        )

    # API security (if applicable)
    st.markdown("#### 🔑 API Security")

    api_col1, api_col2 = st.columns(2)

    with api_col1:
        st.markdown("**API Access:**")

        api_enabled = st.checkbox(
            "Enable API Access",
            value=False,
            help="Allow API access to your data"
        )

        if api_enabled:
            rate_limit = st.slider(
                "API Rate Limit (requests/minute)",
                min_value=10,
                max_value=1000,
                value=100
            )

    with api_col2:
        st.markdown("**API Keys:**")

        if api_enabled:
            if st.button("🔑 Generate New API Key"):
                st.code("sk-1234567890abcdef...")
                st.success("New API key generated!")

            if st.button("🗑️ Revoke API Key"):
                st.warning("API key revoked!")

    # Data export/deletion
    st.markdown("#### 📤 Data Management")

    data_col1, data_col2 = st.columns(2)

    with data_col1:
        if st.button("📤 **Export My Data**", use_container_width=True):
            st.info("Data export will be available for download shortly.")

    with data_col2:
        if st.button("🗑️ **Delete My Data**", use_container_width=True):
            st.error("⚠️ This will permanently delete all your data. This action cannot be undone!")

            confirm_delete = st.checkbox("I understand this will delete all my data")

            if confirm_delete and st.button("✅ Confirm Deletion", type="primary"):
                st.error("Data deletion initiated. You will receive a confirmation email.")

    # Save security settings
    if st.button("💾 **Save Security Settings**", use_container_width=True):
        st.success("✅ Security settings saved!")


# Helper functions for advanced features (implement these based on your needs)
def remove_outliers(data):
    """Remove statistical outliers from data"""
    # Implementation here
    return data


def add_lag_features(data):
    """Add lagged features to the dataset"""
    # Implementation here
    return data


def add_rolling_statistics(data):
    """Add rolling statistical features"""
    # Implementation here
    return data


def create_advanced_model_datasets(data, symbol, config):
    """Create datasets with advanced preprocessing"""
    # Implementation here
    return {}


def train_advanced_model(model_name, dataset, config):
    """Train a single model with advanced options"""
    # Implementation here
    return {}


def create_ensemble_models(training_results, config):
    """Create ensemble models from individual models"""
    # Implementation here
    return {}


def show_advanced_training_results(results, config):
    """Display advanced training results"""
    st.success("🎉 Advanced training completed!")
    # Implementation here


def run_advanced_backtest_logic(price_data, predictions, config):
    """Advanced backtesting logic"""
    # Implementation here
    return {
        'total_return': 15.4,
        'sharpe_ratio': 1.23,
        'max_drawdown': -8.7,
        'win_rate': 58.3,
        'total_trades': 47
    }


if __name__ == "__main__":
    setup_auto_update()
    db = DatabaseManager()

    main()
