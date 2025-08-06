"""
User-friendly interface for non-technical users
"""
import streamlit as st
import plotly.graph_objects as go
from datetime import datetime, timedelta


def show_simple_recommendation(stock_symbol, recommendation, current_price):
    """Show recommendation in simple, non-technical language"""

    st.markdown("---")
    st.markdown("# 🎯 AI RECOMMENDATION")

    action = recommendation['action']
    confidence = recommendation['confidence']

    # Big, clear recommendation
    if action == 'BUY':
        st.success(f"## 🟢 RECOMMENDATION: BUY {stock_symbol.replace('.NS', '')}")
        st.success(f"### 💰 Current Price: ₹{current_price:.2f}")

        emoji = "😊"
        color = "green"
        message = "Our AI thinks this stock will go UP!"

    elif action == 'SELL':
        st.error(f"## 🔴 RECOMMENDATION: SELL {stock_symbol.replace('.NS', '')}")
        st.error(f"### 💰 Current Price: ₹{current_price:.2f}")

        emoji = "😟"
        color = "red"
        message = "Our AI thinks this stock will go DOWN!"

    else:
        st.warning(f"## 🟡 RECOMMENDATION: HOLD {stock_symbol.replace('.NS', '')}")
        st.warning(f"### 💰 Current Price: ₹{current_price:.2f}")

        emoji = "😐"
        color = "orange"
        message = "Our AI thinks this stock won't move much!"

    # Simple explanation
    st.markdown(f"### {emoji} {message}")

    # Confidence explanation
    confidence_explain = {
        'HIGH': "🟢 Very Confident - AI is quite sure about this prediction",
        'MEDIUM': "🟡 Moderately Confident - AI has reasonable confidence",
        'LOW': "🔴 Low Confidence - AI is uncertain, be careful"
    }

    st.info(f"**How confident is the AI?** {confidence_explain.get(confidence, 'Unknown')}")

    # Simple metrics
    col1, col2, col3 = st.columns(3)

    with col1:
        expected_return = recommendation.get('expected_return', 0)
        if abs(expected_return) < 1:
            movement = "Very Small"
        elif abs(expected_return) < 3:
            movement = "Small"
        elif abs(expected_return) < 5:
            movement = "Medium"
        else:
            movement = "Large"

        st.metric("Expected Price Movement", movement, f"{expected_return:+.1f}%")

    with col2:
        risk_explain = {
            'LOW': "🟢 Safe",
            'MEDIUM': "🟡 Moderate",
            'HIGH': "🔴 Risky"
        }
        risk_level = recommendation.get('risk_level', 'UNKNOWN')
        st.metric("Risk Level", risk_explain.get(risk_level, 'Unknown'))

    with col3:
        price_target = recommendation.get('price_target', current_price)
        if price_target:
            potential_gain = ((price_target - current_price) / current_price) * 100
            st.metric("Potential Target", f"₹{price_target:.2f}", f"{potential_gain:+.1f}%")


def show_simple_explanation(recommendation):
    """Show explanation in simple terms"""

    st.markdown("## 💡 Why This Recommendation?")

    reasoning = recommendation.get('reasoning', [])

    if not reasoning:
        st.info("AI couldn't provide specific reasons for this recommendation.")
        return

    for i, reason in enumerate(reasoning, 1):
        # Translate technical terms to simple language
        simple_reason = translate_to_simple(reason)

        if recommendation['action'] == 'BUY':
            st.success(f"**{i}.** {simple_reason}")
        elif recommendation['action'] == 'SELL':
            st.error(f"**{i}.** {simple_reason}")
        else:
            st.warning(f"**{i}.** {simple_reason}")


def translate_to_simple(technical_reason):
    """Convert technical jargon to simple language"""

    # Dictionary of translations
    translations = {
        "AI predicts positive return": "The computer thinks the price will go up",
        "AI predicts negative return": "The computer thinks the price will go down",
        "Direction models favor UP": "Most prediction models say price will rise",
        "Direction models favor DOWN": "Most prediction models say price will fall",
        "models predict UP": "computer models say price will increase",
        "models predict DOWN": "computer models say price will decrease",
        "minimal price movement": "the price probably won't change much",
        "high volatility detected": "this stock's price jumps around a lot",
        "low volatility": "this stock's price is usually stable"
    }

    simple_reason = technical_reason
    for technical, simple in translations.items():
        if technical.lower() in simple_reason.lower():
            simple_reason = simple_reason.lower().replace(technical.lower(), simple)

    return simple_reason.capitalize()


def show_action_plan(recommendation, stock_symbol):
    """Show clear action plan for users"""

    st.markdown("## 🚀 What Should You Do?")

    action = recommendation['action']
    confidence = recommendation['confidence']

    if action == 'BUY':
        st.success("### ✅ BUYING STRATEGY")

        st.markdown("""
        **If you want to buy this stock:**

        1. **💰 Don't invest all your money** - Only invest what you can afford to lose
        2. **⏰ Wait for a good price** - If the price drops a little, that might be a better entry point
        3. **📊 Set a stop-loss** - Sell if the price drops 5-8% below your buying price
        4. **🎯 Have a target** - Consider selling if you make 10-15% profit
        5. **📅 Review in a few days** - Stock predictions change, so check back regularly
        """)

        if confidence == 'LOW':
            st.warning("⚠️ **Since confidence is LOW, be extra careful and invest smaller amounts**")

    elif action == 'SELL':
        st.error("### ❌ SELLING STRATEGY")

        st.markdown("""
        **If you own this stock:**

        1. **📉 Consider selling** - The AI thinks the price might go down
        2. **💡 Don't panic** - Make decisions calmly, not in a hurry
        3. **⏰ Watch for bounces** - Sometimes prices go up a bit before going down
        4. **🔄 Look for alternatives** - Maybe find a better stock to invest in
        5. **📊 Set alerts** - Get notified if the trend changes
        """)

        st.markdown("""
        **If you don't own this stock:**

        1. **🚫 Don't buy now** - Wait for the price to stabilize or find better opportunities
        2. **📝 Add to watchlist** - Keep an eye on it for future opportunities
        """)

    else:  # HOLD
        st.warning("### ⏸️ HOLDING STRATEGY")

        st.markdown("""
        **The best strategy right now:**

        1. **💼 Keep what you have** - If you own the stock, don't sell yet
        2. **⏳ Wait and watch** - The stock isn't showing clear direction
        3. **📊 Check daily** - Conditions can change quickly
        4. **🔍 Look for other opportunities** - Maybe other stocks have clearer signals
        5. **📈 Be ready to act** - When signals become clearer, be prepared to buy or sell
        """)

    # Risk warning
    st.markdown("---")
    st.error("""
    ### ⚠️ IMPORTANT REMINDERS

    - **This is not guaranteed** - Stock prices can be unpredictable
    - **Only invest what you can afford to lose** - Never invest money you need for essentials
    - **Do your own research too** - Don't rely only on AI predictions
    - **Markets can change quickly** - What's true today might not be true tomorrow
    - **Consider talking to a financial advisor** - Especially for large investments
    """)


def show_simple_chart(historical_data, symbol):
    """Show a simple, easy-to-understand price chart"""

    st.markdown("### 📈 Price Trend (Simple View)")

    try:
        # Create a simple line chart
        fig = go.Figure()

        # Main price line
        fig.add_trace(go.Scatter(
            x=historical_data.index,
            y=historical_data['Close'],
            mode='lines',
            name='Stock Price',
            line=dict(color='blue', width=3)
        ))

        # Add recent trend line (last 20 days)
        if len(historical_data) >= 20:
            recent_data = historical_data.tail(20)

            # Simple trend line
            x_values = list(range(len(recent_data)))
            y_values = recent_data['Close'].values

            # Linear regression for trend
            z = np.polyfit(x_values, y_values, 1)
            trend_line = np.poly1d(z)(x_values)

            fig.add_trace(go.Scatter(
                x=recent_data.index,
                y=trend_line,
                mode='lines',
                name='Recent Trend',
                line=dict(color='red', dash='dash', width=2)
            ))

        # Determine trend
        price_change = historical_data['Close'].iloc[-1] - historical_data['Close'].iloc[0]
        if price_change > 0:
            trend_text = "📈 Generally Going UP"
            trend_color = "green"
        else:
            trend_text = "📉 Generally Going DOWN"
            trend_color = "red"

        fig.update_layout(
            title=f'{symbol.replace(".NS", "")} - {trend_text}',
            xaxis_title='Date',
            yaxis_title='Price (₹)',
            height=500,
            showlegend=True
        )

        st.plotly_chart(fig, use_container_width=True)

        # Simple interpretation
        recent_change = ((historical_data['Close'].iloc[-1] - historical_data['Close'].iloc[-10]) /
                         historical_data['Close'].iloc[-10]) * 100

        if recent_change > 5:
            st.success(f"📈 **Good News:** Price is up {recent_change:.1f}% in the last 10 days!")
        elif recent_change < -5:
            st.error(f"📉 **Caution:** Price is down {recent_change:.1f}% in the last 10 days")
        else:
            st.info(f"📊 **Stable:** Price changed only {recent_change:+.1f}% in the last 10 days")

    except Exception as e:
        st.error(f"Could not create chart: {e}")


def create_simple_dashboard():
    """Create a simple dashboard for non-technical users"""

    st.markdown("# 🏠 Simple Stock Analysis Dashboard")
    st.markdown("*Easy stock analysis for everyone*")

    # Quick tips
    with st.expander("💡 **Quick Tips for Beginners**"):
        st.markdown("""
        **🟢 BUY Signal:** AI thinks the stock price will go up
        **🔴 SELL Signal:** AI thinks the stock price will go down  
        **🟡 HOLD Signal:** AI thinks the price won't change much

        **📊 Confidence Levels:**
        - **High:** AI is very confident in its prediction
        - **Medium:** AI has reasonable confidence
        - **Low:** AI is uncertain, be extra careful

        **⚠️ Risk Levels:**
        - **Low Risk:** Usually safer investments
        - **Medium Risk:** Moderate chance of loss
        - **High Risk:** Higher chance of big gains OR big losses

        **💡 Remember:** No prediction is 100% accurate. Always invest responsibly!
        """)

    return True