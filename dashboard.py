"""
Comprehensive dashboard for performance metrics and analytics
"""
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
import pandas as pd
from performance_tracker import PerformanceTracker
from cache_manager import get_cache_manager


def show_comprehensive_dashboard():
    """Main dashboard function"""

    st.markdown("# 📊 AI Stock Analyzer Dashboard")
    st.markdown("*Real-time performance metrics and analytics*")

    # Initialize components
    tracker = PerformanceTracker()
    cache = get_cache_manager()

    # Update results first
    with st.spinner("🔄 Updating prediction results..."):
        tracker.update_all_results()

    # Sidebar controls
    st.sidebar.header("📈 Dashboard Controls")

    # Time period selector
    period_options = {
        "Last 7 days": 7,
        "Last 30 days": 30,
        "Last 90 days": 90,
        "Last 180 days": 180
    }

    selected_period = st.sidebar.selectbox(
        "📅 Time Period",
        options=list(period_options.keys()),
        index=1
    )
    days_back = period_options[selected_period]

    # Refresh button
    if st.sidebar.button("🔄 Refresh Data"):
        cache.clear_cache()
        st.rerun()

    # Cache stats
    with st.sidebar.expander("💾 Cache Statistics"):
        try:
            cache_stats = cache.get_cache_stats()
            st.metric("Cached Files", cache_stats['total_files'])
            st.metric("Cache Size", f"{cache_stats['total_size_mb']:.1f} MB")
        except Exception as e:
            st.error(f"Error loading cache stats: {e}")

    # Main dashboard content
    show_key_metrics(tracker, days_back)
    show_performance_charts(tracker, days_back)
    show_detailed_analytics(tracker, days_back)
    show_live_monitoring(cache)


def show_key_metrics(tracker, days_back):
    """Show key performance metrics"""

    st.markdown("## 🎯 Key Performance Indicators")

    # Get overall performance
    overall_perf = tracker.get_overall_performance(days_back)
    daily_stats = tracker.get_daily_prediction_stats(days_back)

    # Calculate additional metrics
    total_predictions_period = daily_stats['total_predictions'].sum() if len(daily_stats) > 0 else 0
    avg_daily_predictions = daily_stats['total_predictions'].mean() if len(daily_stats) > 0 else 0
    unique_stocks = daily_stats['unique_stocks'].sum() if len(daily_stats) > 0 else 0

    # Display metrics in columns
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        accuracy_color = "normal"
        if overall_perf['directional_accuracy'] > 60:
            accuracy_color = "inverse"
        elif overall_perf['directional_accuracy'] < 50:
            accuracy_color = "off"

        st.metric(
            "🎯 Directional Accuracy",
            f"{overall_perf['directional_accuracy']:.1f}%",
            delta=f"{overall_perf['directional_accuracy'] - 50:.1f}% vs random",
            delta_color=accuracy_color
        )

    with col2:
        st.metric(
            "📊 Total Predictions",
            f"{total_predictions_period:,}",
            delta=f"{avg_daily_predictions:.0f} per day"
        )

    with col3:
        return_perf = overall_perf['avg_simulated_return']
        return_color = "normal" if return_perf > 0 else "inverse"

        st.metric(
            "💰 Avg Simulated Return",
            f"{return_perf:+.2f}%",
            delta=f"vs market",
            delta_color=return_color
        )

    with col4:
        st.metric(
            "🏢 Unique Stocks",
            f"{unique_stocks:,}",
            delta=f"Analyzed"
        )

    # Additional metrics row
    col5, col6, col7, col8 = st.columns(4)

    with col5:
        error_color = "inverse" if overall_perf['avg_return_error'] < 3 else "normal"
        st.metric(
            "📉 Avg Prediction Error",
            f"{overall_perf['avg_return_error']:.2f}%",
            delta="Lower is better",
            delta_color=error_color
        )

    with col6:
        st.metric(
            "🔍 Return Accuracy",
            f"{overall_perf['return_accuracy']:.1f}%",
            delta="Within 1% error"
        )

    with col7:
        cache_manager = get_cache_manager()
        cache_stats = cache_manager.get_cache_stats()
        st.metric(
            "⚡ Response Time",
            "< 2 sec",
            delta=f"{cache_stats['total_files']} cached"
        )

    with col8:
        # System health indicator
        if overall_perf['directional_accuracy'] > 55:
            health_status = "🟢 Healthy"
            health_delta = "System performing well"
        elif overall_perf['directional_accuracy'] > 50:
            health_status = "🟡 Fair"
            health_delta = "Room for improvement"
        else:
            health_status = "🔴 Needs Attention"
            health_delta = "Consider model retraining"

        st.metric(
            "🏥 System Health",
            health_status,
            delta=health_delta
        )


def show_performance_charts(tracker, days_back):
    """Show performance visualization charts"""

    st.markdown("## 📈 Performance Analytics")

    # Get charts
    charts = tracker.create_performance_charts(days_back)

    # Display charts in tabs
    if charts:
        chart_tabs = st.tabs(list(charts.keys()))

        for tab, (chart_name, chart) in zip(chart_tabs, charts.items()):
            with tab:
                st.plotly_chart(chart, use_container_width=True)
    else:
        st.info("📊 No data available for charts. Make some predictions first!")

    # Model comparison table
    model_perf = tracker.get_model_performance(days_back)

    if model_perf:
        st.markdown("### 🤖 Detailed Model Performance")

        # Convert to DataFrame for better display
        model_data = []
        for model_name, metrics in model_perf.items():
            model_data.append({
                'Model': model_name.replace('_', ' ').title(),
                'Predictions': metrics['total_predictions'],
                'Directional Accuracy': f"{metrics['directional_accuracy']:.1f}%",
                'Return Accuracy': f"{metrics['return_accuracy']:.1f}%",
                'Avg Error': f"{metrics['avg_return_error']:.2f}%",
                'Simulated Return': f"{metrics['avg_simulated_return']:+.2f}%"
            })

        model_df = pd.DataFrame(model_data)
        model_df = model_df.sort_values('Directional Accuracy', ascending=False)

        # Highlight best model
        st.dataframe(
            model_df,
            use_container_width=True,
            hide_index=True
        )

        # Show best model
        best_model = model_df.iloc[0]
        st.success(
            f"🏆 **Best Performing Model:** {best_model['Model']} with {best_model['Directional Accuracy']} accuracy")


def show_detailed_analytics(tracker, days_back):
    """Show detailed analytics and insights"""

    st.markdown("## 🔍 Detailed Analytics")

    # Popular stocks analysis
    popular_stocks = tracker.get_popular_stocks(days_back)
    daily_stats = tracker.get_daily_prediction_stats(days_back)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 🔥 Most Predicted Stocks")

        if len(popular_stocks) > 0:
            # Create a more detailed popular stocks table
            popular_stocks['Stock'] = popular_stocks['symbol'].str.replace('.NS', '')
            popular_stocks['Predictions'] = popular_stocks['prediction_count']

            # Add percentage
            total_predictions = popular_stocks['prediction_count'].sum()
            popular_stocks['Share'] = (popular_stocks['prediction_count'] / total_predictions * 100).round(1)

            display_df = popular_stocks[['Stock', 'Predictions', 'Share']].copy()
            display_df['Share'] = display_df['Share'].apply(lambda x: f"{x}%")

            st.dataframe(display_df, use_container_width=True, hide_index=True)
        else:
            st.info("No prediction data available for this period")

    with col2:
        st.markdown("### 📅 Daily Activity Trends")

        if len(daily_stats) > 0:
            # Show recent activity
            recent_stats = daily_stats.head(10)

            for _, row in recent_stats.iterrows():
                date_str = pd.to_datetime(row['date']).strftime('%Y-%m-%d')
                st.metric(
                    f"📅 {date_str}",
                    f"{row['total_predictions']} predictions",
                    delta=f"{row['unique_stocks']} stocks"
                )
        else:
            st.info("No daily activity data available")

    # Performance insights
    st.markdown("### 💡 Performance Insights")

    # Generate insights based on data
    insights = []
    overall_perf = tracker.get_overall_performance(days_back)

    if overall_perf['directional_accuracy'] > 60:
        insights.append("🎯 Excellent directional accuracy! Models are performing well.")
    elif overall_perf['directional_accuracy'] < 45:
        insights.append("⚠️ Low directional accuracy detected. Consider model retraining.")

    if overall_perf['avg_return_error'] > 5:
        insights.append("📊 High prediction error variance. Review feature engineering.")

    if overall_perf['avg_simulated_return'] > 5:
        insights.append("💰 Strong simulated returns! Strategy shows profit potential.")

    if len(daily_stats) > 0:
        prediction_trend = daily_stats['total_predictions'].diff().mean()
        if prediction_trend > 1:
            insights.append("📈 Increasing user engagement - prediction volume is growing!")
        elif prediction_trend < -1:
            insights.append("📉 Declining usage detected. Consider user engagement improvements.")

    if insights:
        for insight in insights:
            st.info(insight)
    else:
        st.info("💡 Collect more data to generate meaningful insights.")


def show_live_monitoring(cache_manager):
    """Show live monitoring section"""

    st.markdown("## 📡 Live System Monitoring")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("### ⚡ System Performance")

        # Cache statistics
        cache_stats = cache_manager.get_cache_stats()

        st.metric("📁 Cache Files", cache_stats['total_files'])
        st.metric("💾 Cache Size", f"{cache_stats['total_size_mb']:.1f} MB")

        # Performance indicators
        if cache_stats['total_files'] > 0:
            st.success("🟢 Caching System: Active")
        else:
            st.warning("🟡 Caching System: No data")

    with col2:
        st.markdown("### 🔄 Data Freshness")

        # Show data age
        now = datetime.now()

        st.metric(
            "🕐 Last Update",
            now.strftime("%H:%M:%S"),
            delta="Live monitoring active"
        )

        # Auto-refresh toggle
        auto_refresh = st.checkbox("🔄 Auto-refresh (30s)", value=False)

        if auto_refresh:
            st.rerun()

    with col3:
        st.markdown("### ⚙️ Quick Actions")

        if st.button("🗑️ Clear Cache", use_container_width=True):
            cache_manager.clear_cache()
            st.success("Cache cleared!")
            st.rerun()

        if st.button("📊 Export Data", use_container_width=True):
            # Generate export (placeholder)
            st.info("Export functionality coming soon!")

        if st.button("🔄 Force Refresh", use_container_width=True):
            st.rerun()


# Auto-update functionality
def setup_auto_update():
    """Setup automatic updates"""

    # Check if it's a new day and update results
    if 'last_update_date' not in st.session_state:
        st.session_state.last_update_date = datetime.now().date()

    current_date = datetime.now().date()

    if current_date > st.session_state.last_update_date:
        # New day - update all results
        tracker = PerformanceTracker()
        tracker.update_all_results()
        st.session_state.last_update_date = current_date

        # Show notification
        st.toast("📊 Prediction results updated for new day!", icon="✅")


if __name__ == "__main__":
    show_comprehensive_dashboard()