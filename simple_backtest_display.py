"""
Simple backtesting display for non-technical users
"""
import streamlit as st
import plotly.graph_objects as go


def show_simple_backtest_results(results):
    """Show backtesting results in simple terms"""

    st.markdown("## 💰 How Would You Have Done?")
    st.markdown("*If you had followed AI recommendations in the past*")

    # Extract key metrics with safe defaults
    total_return = results.get('total_return', 0)
    final_value = results.get('final_value', 100000)
    initial_value = 100000  # Assume ₹1 lakh starting
    win_rate = results.get('win_rate', 0)
    total_trades = results.get('total_trades', 0)

    # Simple explanation
    profit_loss = final_value - initial_value

    if profit_loss > 0:
        st.success(f"### 🎉 Good News! You would have MADE ₹{profit_loss:,.0f}")
        outcome_emoji = "😊"
    elif profit_loss < 0:
        st.error(f"### 😞 You would have LOST ₹{abs(profit_loss):,.0f}")
        outcome_emoji = "😟"
    else:
        st.info("### 😐 You would have broken even")
        outcome_emoji = "😐"

    # Simple metrics
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Starting Money",
            f"₹{initial_value:,}",
            "What you invested"
        )

    with col2:
        st.metric(
            "Final Amount",
            f"₹{final_value:,.0f}",
            f"₹{profit_loss:+,.0f}"
        )

    with col3:
        st.metric(
            "Total Return",
            f"{total_return:+.1f}%",
            "Profit/Loss percentage"
        )

    # Trading activity
    if total_trades > 0:
        st.markdown("### 📊 Trading Activity")

        activity_col1, activity_col2 = st.columns(2)

        with activity_col1:
            st.metric("Total Trades", f"{total_trades}", "Buy & Sell orders")

        with activity_col2:
            if win_rate > 0:
                st.metric("Success Rate", f"{win_rate:.0f}%", "Profitable trades")

        # Explanation of results
        st.markdown("### 🔍 What This Means")

        if total_return > 10:
            st.success(f"""
            **Excellent Performance! {outcome_emoji}**

            - Following AI recommendations would have been very profitable
            - You made {total_return:.1f}% return, which is great!
            - The AI made {total_trades} trades and {win_rate:.0f}% were successful
            """)

        elif total_return > 0:
            st.info(f"""
            **Positive Results {outcome_emoji}**

            - Following AI recommendations would have made you money
            - You made {total_return:.1f}% return
            - The AI made {total_trades} trades with {win_rate:.0f}% success rate
            """)

        elif total_return > -5:
            st.warning(f"""
            **Mixed Results {outcome_emoji}**

            - Following AI would have resulted in small losses
            - You lost {abs(total_return):.1f}%, which isn't too bad
            - The AI made {total_trades} trades but only {win_rate:.0f}% were profitable
            """)

        else:
            st.error(f"""
            **Poor Performance {outcome_emoji}**

            - Following AI recommendations would have lost money
            - You lost {abs(total_return):.1f}% of your investment
            - The AI made {total_trades} trades but only {win_rate:.0f}% were successful
            """)

    else:
        st.warning("### ⚠️ No Trading Activity")
        st.info("The AI didn't generate any buy/sell signals during this period. This might mean:")
        st.write("- The market conditions weren't suitable for trading")
        st.write("- The AI was being cautious")
        st.write("- The stock didn't show clear patterns")

    # Important disclaimers
    st.markdown("---")
    st.error("""
    ### ⚠️ Important Notes

    **Past Performance ≠ Future Results**
    - These are historical results
    - Future performance might be completely different
    - Stock markets are unpredictable

    **This is Educational Only**
    - Not financial advice
    - Always do your own research
    - Consider consulting a financial advisor
    """)


def create_simple_performance_chart(equity_curve, symbol):
    """Create simple performance chart"""

    if equity_curve is None or len(equity_curve) == 0:
        st.warning("No performance data available to chart")
        return

    try:
        fig = go.Figure()

        # Portfolio value over time
        fig.add_trace(go.Scatter(
            x=equity_curve.index,
            y=equity_curve.values,
            mode='lines',
            name='Your Portfolio Value',
            line=dict(color='blue', width=3),
            fill='tonexty'
        ))

        # Starting line
        fig.add_hline(
            y=equity_curve.iloc[0],
            line_dash="dash",
            line_color="gray",
            annotation_text="Starting Value"
        )

        # Determine overall trend
        start_value = equity_curve.iloc[0]
        end_value = equity_curve.iloc[-1]

        if end_value > start_value:
            title_color = "green"
            title_icon = "📈"
        else:
            title_color = "red"
            title_icon = "📉"

        fig.update_layout(
            title=f'{title_icon} {symbol.replace(".NS", "")} - Portfolio Performance Over Time',
            xaxis_title='Date',
            yaxis_title='Portfolio Value (₹)',
            height=500,
            showlegend=False
        )

        st.plotly_chart(fig, use_container_width=True)

        # Simple interpretation
        total_change = ((end_value - start_value) / start_value) * 100

        if total_change > 0:
            st.success(f"🎉 **Great!** Your portfolio grew by {total_change:.1f}% over this period!")
        else:
            st.error(f"😞 **Tough period.** Your portfolio decreased by {abs(total_change):.1f}%")

    except Exception as e:
        st.error(f"Could not create performance chart: {e}")