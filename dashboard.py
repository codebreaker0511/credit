import streamlit as st
import requests
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
from datetime import datetime, timedelta
import json
import time
import warnings
warnings.filterwarnings('ignore')

# Configure Streamlit page
st.set_page_config(
    page_title="Credit Intelligence Platform",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        text-align: center;
        margin-bottom: 2rem;
        background: linear-gradient(90deg, #1e3c72, #2a5298);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    
    .metric-card {
        background: white;
        padding: 1rem;
        border-radius: 10px;
        box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        border-left: 4px solid #2a5298;
    }
    
    .score-excellent {
        background: linear-gradient(90deg, #10b981, #059669);
        color: white;
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
    }
    
    .score-good {
        background: linear-gradient(90deg, #3b82f6, #1d4ed8);
        color: white;
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
    }
    
    .score-fair {
        background: linear-gradient(90deg, #f59e0b, #d97706);
        color: white;
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
    }
    
    .score-poor {
        background: linear-gradient(90deg, #ef4444, #dc2626);
        color: white;
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
    }
    
    .factor-positive {
        background: #ecfdf5;
        border-left: 4px solid #10b981;
        padding: 0.5rem;
        margin: 0.5rem 0;
        border-radius: 5px;
    }
    
    .factor-negative {
        background: #fef2f2;
        border-left: 4px solid #ef4444;
        padding: 0.5rem;
        margin: 0.5rem 0;
        border-radius: 5px;
    }
    
    .trend-up {
        color: #10b981;
        font-weight: bold;
    }
    
    .trend-down {
        color: #ef4444;
        font-weight: bold;
    }
    
    .trend-stable {
        color: #6b7280;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

class CreditDashboard:
    """Main dashboard class for Credit Intelligence Platform"""
    
    def __init__(self, api_base_url="http://localhost:8000"):
        self.api_base_url = api_base_url
        self.session = requests.Session()
        
    def check_api_connection(self):
        """Check if API is running"""
        try:
            response = self.session.get(f"{self.api_base_url}/", timeout=5)
            return response.status_code == 200
        except:
            return False
    
    def get_available_tickers(self):
        """Get list of available tickers"""
        try:
            response = self.session.get(f"{self.api_base_url}/api/tickers", timeout=10)
            if response.status_code == 200:
                return response.json()["tickers"]
            return []
        except Exception as e:
            st.error(f"Failed to fetch tickers: {e}")
            return []
    
    def get_credit_score(self, ticker):
        """Get credit score analysis"""
        try:
            response = self.session.post(
                f"{self.api_base_url}/api/score",
                json={"ticker": ticker},
                timeout=30
            )
            if response.status_code == 200:
                return response.json()
            else:
                st.error(f"Failed to get score: {response.text}")
                return None
        except Exception as e:
            st.error(f"Error getting credit score: {e}")
            return None
    
    def get_historical_data(self, ticker, days=30):
        """Get historical trend data"""
        try:
            response = self.session.post(
                f"{self.api_base_url}/api/historical",
                json={"ticker": ticker, "days": days},
                timeout=20
            )
            if response.status_code == 200:
                return response.json()
            return None
        except Exception as e:
            st.error(f"Error getting historical data: {e}")
            return None
    
    def get_dashboard_summary(self):
        """Get dashboard summary statistics"""
        try:
            response = self.session.get(f"{self.api_base_url}/api/dashboard/summary", timeout=10)
            if response.status_code == 200:
                return response.json()
            return None
        except Exception as e:
            st.warning(f"Could not fetch dashboard summary: {e}")
            return None

def display_score_card(analysis_data):
    """Display the main credit score card"""
    analysis = analysis_data["analysis"]
    score = analysis["score"]
    rating = analysis["rating"]
    
    # Determine card style based on rating
    if rating == "Excellent":
        card_class = "score-excellent"
    elif rating == "Good":
        card_class = "score-good"
    elif rating == "Fair":
        card_class = "score-fair"
    else:
        card_class = "score-poor"
    
    st.markdown(f"""
    <div class="{card_class}">
        <h2 style="margin: 0; font-size: 2rem;">{score}</h2>
        <h3 style="margin: 0.5rem 0;">{rating}</h3>
        <p style="margin: 0; opacity: 0.9;">{analysis["risk_summary"]}</p>
    </div>
    """, unsafe_allow_html=True)
    
    return score, rating

def display_key_factors(key_factors):
    """Display key factors affecting the credit score"""
    st.subheader("🎯 Key Factors")
    
    for factor in key_factors[:5]:  # Show top 5 factors
        impact_class = "factor-positive" if factor["impact"] == "positive" else "factor-negative"
        impact_emoji = "✅" if factor["impact"] == "positive" else "⚠️"
        
        st.markdown(f"""
        <div class="{impact_class}">
            <strong>{impact_emoji} {factor["factor"]}</strong><br>
            <small>Value: {factor["value"]}{factor["unit"]} | Impact: {factor["importance"]}%</small><br>
            <em>{factor["description"]}</em>
        </div>
        """, unsafe_allow_html=True)

def display_trend_analysis(trend_analysis):
    """Display trend analysis with visual indicators"""
    st.subheader("📈 Trend Analysis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**Short-term Trend (5 days)**")
        short_term = trend_analysis["short_term"]
        trend_emoji = get_trend_emoji(short_term["change"])
        trend_class = get_trend_class(short_term["change"])
        
        st.markdown(f"""
        <div class="metric-card">
            <span class="{trend_class}">{trend_emoji} {short_term["trend"]}</span><br>
            <strong>{short_term["change"]:+.2f}%</strong>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("**Medium-term Trend (20 days)**")
        medium_term = trend_analysis["medium_term"]
        trend_emoji = get_trend_emoji(medium_term["change"])
        trend_class = get_trend_class(medium_term["change"])
        
        st.markdown(f"""
        <div class="metric-card">
            <span class="{trend_class}">{trend_emoji} {medium_term["trend"]}</span><br>
            <strong>{medium_term["change"]:+.2f}%</strong>
        </div>
        """, unsafe_allow_html=True)
    
    col3, col4 = st.columns(2)
    
    with col3:
        st.markdown("**Volatility Assessment**")
        volatility = trend_analysis["volatility_assessment"]
        vol_emoji = "🔴" if volatility == "High" else "🟡" if volatility == "Moderate" else "🟢"
        st.markdown(f"{vol_emoji} **{volatility}**")
    
    with col4:
        st.markdown("**Market Sentiment**")
        sentiment = trend_analysis["sentiment_trend"]
        sent_emoji = "😊" if sentiment == "Positive" else "😐" if sentiment == "Neutral" else "😟"
        st.markdown(f"{sent_emoji} **{sentiment}**")

def get_trend_emoji(change):
    """Get emoji based on trend direction"""
    if change > 2:
        return "🚀"
    elif change > 0:
        return "📈"
    elif change > -2:
        return "📊"
    else:
        return "📉"

def get_trend_class(change):
    """Get CSS class based on trend direction"""
    if change > 0:
        return "trend-up"
    elif change < 0:
        return "trend-down"
    else:
        return "trend-stable"

def create_historical_chart(historical_data, ticker):
    """Create historical price and volatility chart"""
    if not historical_data or not historical_data.get("data"):
        st.warning("No historical data available")
        return
    
    df = pd.DataFrame(historical_data["data"])
    df['date'] = pd.to_datetime(df['date'])
    df = df.dropna(subset=['price'])
    
    if df.empty:
        st.warning("No valid historical data to display")
        return
    
    # Create subplot with secondary y-axis
    fig = make_subplots(
        rows=2, cols=1,
        subplot_titles=['Price Trend', 'Volatility'],
        vertical_spacing=0.1,
        specs=[[{"secondary_y": False}], [{"secondary_y": False}]]
    )
    
    # Price chart
    fig.add_trace(
        go.Scatter(
            x=df['date'],
            y=df['price'],
            mode='lines',
            name='Price',
            line=dict(color='#2a5298', width=2),
            hovertemplate='<b>Date</b>: %{x}<br><b>Price</b>: $%{y:.2f}<extra></extra>'
        ),
        row=1, col=1
    )
    
    # Volatility chart (if available)
    if 'volatility' in df.columns and not df['volatility'].isna().all():
        fig.add_trace(
            go.Scatter(
                x=df['date'],
                y=df['volatility'],
                mode='lines',
                name='Volatility',
                line=dict(color='#ef4444', width=2),
                hovertemplate='<b>Date</b>: %{x}<br><b>Volatility</b>: %{y:.2%}<extra></extra>'
            ),
            row=2, col=1
        )
    
    fig.update_layout(
        title=f"{ticker} - Historical Performance",
        height=600,
        showlegend=True,
        hovermode='x unified'
    )
    
    fig.update_xaxes(title_text="Date")
    fig.update_yaxes(title_text="Price ($)", row=1, col=1)
    fig.update_yaxes(title_text="Volatility", row=2, col=1)
    
    st.plotly_chart(fig, use_container_width=True)

def create_feature_importance_chart(analysis_data):
    """Create feature importance visualization"""
    key_factors = analysis_data["analysis"]["key_factors"]
    
    if not key_factors:
        return
    
    # Prepare data
    factors = [f["factor"] for f in key_factors]
    importance = [f["importance"] for f in key_factors]
    colors = ['#10b981' if f["impact"] == "positive" else '#ef4444' for f in key_factors]
    
    fig = go.Figure(data=[
        go.Bar(
            x=importance,
            y=factors,
            orientation='h',
            marker=dict(color=colors),
            text=[f'{imp:.1f}%' for imp in importance],
            textposition='inside',
            hovertemplate='<b>%{y}</b><br>Importance: %{x:.1f}%<extra></extra>'
        )
    ])
    
    fig.update_layout(
        title="Feature Importance",
        xaxis_title="Importance (%)",
        height=400,
        margin=dict(l=150)
    )
    
    st.plotly_chart(fig, use_container_width=True)

def display_recommendation_panel(analysis):
    """Display recommendation and risk assessment"""
    st.subheader("💡 Investment Recommendation")
    
    recommendation = analysis["recommendation"]
    risk_level = analysis["risk_level"]
    
    # Risk level styling
    if risk_level == "Low":
        risk_color = "#10b981"
        risk_emoji = "🟢"
    elif risk_level == "Moderate":
        risk_color = "#f59e0b"
        risk_emoji = "🟡"
    else:
        risk_color = "#ef4444"
        risk_emoji = "🔴"
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.markdown(f"""
        <div class="metric-card" style="text-align: center;">
            <h3 style="margin: 0; color: {risk_color};">{risk_emoji} {risk_level} Risk</h3>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <strong>Recommendation:</strong><br>
            {recommendation}
        </div>
        """, unsafe_allow_html=True)

def main():
    """Main dashboard application"""
    
    # Header
    st.markdown('<h1 class="main-header">Credit Intelligence Platform</h1>', unsafe_allow_html=True)
    st.markdown("---")
    
    # Initialize dashboard
    dashboard = CreditDashboard()
    
    # Check API connection
    if not dashboard.check_api_connection():
        st.error("🚨 **API Connection Failed!** Please ensure the FastAPI server is running on http://localhost:8000")
        st.info("To start the API server, run: `python main.py` in your project directory")
        st.stop()
    
    # Sidebar
    with st.sidebar:
        st.header("🎛️ Controls")
        
        # Get available tickers
        tickers = dashboard.get_available_tickers()
        
        if not tickers:
            st.error("No tickers available. Please run data ingestion first.")
            st.stop()
        
        selected_ticker = st.selectbox(
            "Select Company",
            tickers,
            help="Choose a company to analyze"
        )
        
        historical_days = st.slider(
            "Historical Period (days)",
            min_value=7,
            max_value=90,
            value=30,
            help="Select time period for trend analysis"
        )
        
        auto_refresh = st.checkbox(
            "Auto-refresh (30s)",
            value=False,
            help="Automatically refresh data every 30 seconds"
        )
        
        if st.button("🔄 Refresh Data", use_container_width=True):
            st.rerun()
        
        # Dashboard summary
        st.markdown("---")
        st.subheader("📊 System Status")
        summary = dashboard.get_dashboard_summary()
        if summary:
            st.metric("Total Companies", summary.get("total_companies", 0))
            st.metric("Recent News", summary.get("recent_news", 0))
            if summary.get("model_info", {}).get("accuracy"):
                st.metric("Model Accuracy", f"{summary['model_info']['accuracy']:.1%}")
    
    # Main content
    if selected_ticker:
        # Get credit analysis
        with st.spinner(f"Analyzing {selected_ticker}..."):
            analysis_data = dashboard.get_credit_score(selected_ticker)
        
        if not analysis_data:
            st.error("Failed to get credit analysis. Please check the logs.")
            st.stop()
        
        # Display main score card
        score, rating = display_score_card(analysis_data)
        
        st.markdown("---")
        
        # Main content columns
        col1, col2 = st.columns([2, 1])
        
        with col1:
            # Key factors
            display_key_factors(analysis_data["analysis"]["key_factors"])
            
            # Feature importance chart
            create_feature_importance_chart(analysis_data)
        
        with col2:
            # Trend analysis
            display_trend_analysis(analysis_data["analysis"]["trend_analysis"])
            
            # Recommendation panel
            display_recommendation_panel(analysis_data["analysis"])
        
        st.markdown("---")
        
        # Historical trends section
        st.subheader("📊 Historical Performance")
        
        with st.spinner("Loading historical data..."):
            historical_data = dashboard.get_historical_data(selected_ticker, historical_days)
        
        if historical_data:
            create_historical_chart(historical_data, selected_ticker)
        
        # Technical details expander
        with st.expander("🔧 Technical Details", expanded=False):
            st.subheader("Raw Features")
            features_df = pd.DataFrame([analysis_data["features"]]).T
            features_df.columns = ["Value"]
            st.dataframe(features_df)
            
            st.subheader("Analysis Timestamp")
            st.text(analysis_data["timestamp"])
            
            if st.button("Export Analysis (JSON)"):
                st.download_button(
                    "Download Analysis",
                    data=json.dumps(analysis_data, indent=2),
                    file_name=f"{selected_ticker}_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                    mime="application/json"
                )
    
    # Auto-refresh functionality
    if auto_refresh:
        time.sleep(30)
        st.rerun()

if __name__ == "__main__":
    main()