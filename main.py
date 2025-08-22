from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import pandas as pd
import numpy as np
from sqlalchemy import create_engine, text
import joblib
from datetime import datetime, timedelta
from typing import List, Dict, Optional
import logging
from pathlib import Path
import asyncio
import json
from pydantic import BaseModel

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Credit Intelligence Platform", version="1.0.0")

# Enable CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Database connection
DATABASE_URL = "sqlite:///credit_data.db"
engine = create_engine(DATABASE_URL)

# Load model data
try:
    model_data = joblib.load('credit_scoring_model.pkl')
    logger.info("Model loaded successfully")
except Exception as e:
    logger.error(f"Failed to load model: {e}")
    model_data = None

class CreditAnalysis:
    """Credit analysis and explanation generator"""
    
    def __init__(self):
        self.credit_ranges = {
            'Excellent': (750, 850),
            'Good': (700, 749), 
            'Fair': (650, 699),
            'Poor': (600, 649),
            'Very Poor': (300, 599)
        }
        
        self.risk_factors = {
            'price_volatility': 'Market Volatility Risk',
            'debt_to_equity': 'Leverage Risk', 
            'current_ratio': 'Liquidity Risk',
            'profit_margin': 'Profitability Risk',
            'pe_ratio': 'Valuation Risk',
            'avg_sentiment': 'Market Sentiment Risk',
            'vix': 'Market Stress Level',
            'unemployment_rate': 'Economic Environment'
        }
    
    def get_credit_rating(self, score):
        """Get credit rating from score"""
        for rating, (min_score, max_score) in self.credit_ranges.items():
            if min_score <= score <= max_score:
                return rating
        return 'Unknown'
    
    def generate_explanation(self, features: Dict, score: float, feature_importance: Dict) -> Dict:
        """Generate plain-language explanation for credit score"""
        
        rating = self.get_credit_rating(score)
        
        # Sort features by importance
        sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
        top_factors = sorted_features[:5]
        
        # Generate factor explanations
        explanations = []
        risk_level = "Low"
        
        for feature, importance in top_factors:
            if feature in features:
                value = features[feature]
                explanation = self._explain_feature(feature, value, importance)
                if explanation:
                    explanations.append(explanation)
        
        # Determine overall risk assessment
        if score >= 700:
            risk_level = "Low"
            risk_summary = "Strong financial position with stable fundamentals."
        elif score >= 650:
            risk_level = "Moderate" 
            risk_summary = "Generally stable but with some areas of concern."
        else:
            risk_level = "High"
            risk_summary = "Significant financial risks identified requiring attention."
        
        # Generate trend analysis
        trend_analysis = self._generate_trend_analysis(features)
        
        return {
            'score': round(score, 1),
            'rating': rating,
            'risk_level': risk_level,
            'risk_summary': risk_summary,
            'key_factors': explanations,
            'trend_analysis': trend_analysis,
            'recommendation': self._generate_recommendation(score, features)
        }
    
    def _explain_feature(self, feature: str, value: float, importance: float) -> Dict:
        """Explain individual feature impact"""
        
        explanations = {
            'price_volatility': {
                'name': 'Price Volatility',
                'good_threshold': 0.3,
                'direction': 'lower_better',
                'unit': '%',
                'description': 'measures price stability over time'
            },
            'debt_to_equity': {
                'name': 'Debt-to-Equity Ratio', 
                'good_threshold': 0.5,
                'direction': 'lower_better',
                'unit': 'x',
                'description': 'indicates leverage and financial risk'
            },
            'current_ratio': {
                'name': 'Current Ratio',
                'good_threshold': 1.5,
                'direction': 'higher_better', 
                'unit': 'x',
                'description': 'measures short-term liquidity strength'
            },
            'profit_margin': {
                'name': 'Profit Margin',
                'good_threshold': 0.10,
                'direction': 'higher_better',
                'unit': '%',
                'description': 'shows operational efficiency and profitability'
            },
            'pe_ratio': {
                'name': 'P/E Ratio',
                'good_threshold': 25,
                'direction': 'moderate_better',
                'unit': 'x',
                'description': 'indicates market valuation relative to earnings'
            },
            'avg_sentiment': {
                'name': 'Market Sentiment',
                'good_threshold': 0.1,
                'direction': 'higher_better',
                'unit': '',
                'description': 'reflects overall market perception'
            }
        }
        
        if feature not in explanations:
            return None
            
        config = explanations[feature]
        
        # Determine impact
        if config['direction'] == 'lower_better':
            impact = 'positive' if value < config['good_threshold'] else 'negative'
            comparison = 'below' if value < config['good_threshold'] else 'above'
        elif config['direction'] == 'higher_better':
            impact = 'positive' if value > config['good_threshold'] else 'negative'
            comparison = 'above' if value > config['good_threshold'] else 'below'
        else:  # moderate_better
            impact = 'positive' if 10 <= value <= config['good_threshold'] else 'negative'
            comparison = 'within reasonable range' if 10 <= value <= config['good_threshold'] else 'outside normal range'
        
        return {
            'factor': config['name'],
            'value': round(value, 3),
            'unit': config['unit'],
            'impact': impact,
            'importance': round(importance * 100, 1),
            'description': f"{config['name']} is {comparison} optimal levels and {config['description']}",
            'comparison': comparison
        }
    
    def _generate_trend_analysis(self, features: Dict) -> Dict:
        """Generate trend analysis based on recent performance"""
        
        short_term_change = features.get('price_change_5d', 0)
        medium_term_change = features.get('price_change_20d', 0) 
        volatility = features.get('price_volatility', 0.2)
        sentiment = features.get('avg_sentiment', 0)
        
        # Determine trends
        if short_term_change > 0.05:
            short_term_trend = "Strongly Positive"
        elif short_term_change > 0.01:
            short_term_trend = "Positive"
        elif short_term_change > -0.01:
            short_term_trend = "Stable"
        elif short_term_change > -0.05:
            short_term_trend = "Negative"
        else:
            short_term_trend = "Strongly Negative"
        
        if medium_term_change > 0.10:
            medium_term_trend = "Strong Upward"
        elif medium_term_change > 0.02:
            medium_term_trend = "Upward"
        elif medium_term_change > -0.02:
            medium_term_trend = "Sideways"
        elif medium_term_change > -0.10:
            medium_term_trend = "Downward"
        else:
            medium_term_trend = "Strong Downward"
        
        return {
            'short_term': {
                'trend': short_term_trend,
                'change': round(short_term_change * 100, 2),
                'period': '5 days'
            },
            'medium_term': {
                'trend': medium_term_trend, 
                'change': round(medium_term_change * 100, 2),
                'period': '20 days'
            },
            'volatility_assessment': 'High' if volatility > 0.4 else 'Moderate' if volatility > 0.2 else 'Low',
            'sentiment_trend': 'Positive' if sentiment > 0.1 else 'Negative' if sentiment < -0.1 else 'Neutral'
        }
    
    def _generate_recommendation(self, score: float, features: Dict) -> str:
        """Generate investment/lending recommendation"""
        
        if score >= 750:
            return "Excellent credit quality. Low default risk. Suitable for investment grade portfolios."
        elif score >= 700:
            return "Good credit quality with manageable risks. Appropriate for balanced portfolios."
        elif score >= 650:
            return "Fair credit quality. Monitor key risk factors closely. Suitable for higher-yield strategies."
        elif score >= 600:
            return "Below investment grade. Significant risks present. Requires active monitoring."
        else:
            return "High credit risk. Not recommended for conservative portfolios. Consider only with appropriate risk premiums."

# Initialize analysis engine
credit_analyzer = CreditAnalysis()

# API Models
class ScoreRequest(BaseModel):
    ticker: str

class HistoricalRequest(BaseModel):
    ticker: str
    days: int = 30

# API Endpoints
@app.get("/")
async def root():
    return {"message": "Credit Intelligence Platform API", "status": "running"}

@app.get("/api/tickers")
async def get_available_tickers():
    """Get list of available tickers"""
    try:
        with engine.connect() as conn:
            result = conn.execute(text("SELECT DISTINCT ticker FROM stock_prices ORDER BY ticker"))
            tickers = [row[0] for row in result.fetchall()]
        return {"tickers": tickers}
    except Exception as e:
        logger.error(f"Error getting tickers: {e}")
        raise HTTPException(status_code=500, detail="Failed to retrieve tickers")

@app.post("/api/score")
async def get_credit_score(request: ScoreRequest):
    """Get credit score and explanation for a ticker"""
    
    if not model_data:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    try:
        # Get latest features for the ticker
        features = await get_latest_features(request.ticker)
        
        if not features:
            raise HTTPException(status_code=404, detail=f"No data found for ticker {request.ticker}")
        
        # Make prediction
        model = model_data['model']
        scaler = model_data['scaler']
        feature_names = model_data['feature_names']
        feature_importance = model_data['feature_importance']
        
        # Prepare features for prediction
        feature_vector = []
        for feature_name in feature_names:
            feature_vector.append(features.get(feature_name, 0))
        
        X = np.array(feature_vector).reshape(1, -1)
        X_scaled = scaler.transform(X)
        
        # Predict
        score = model.predict(X_scaled)[0]
        score = np.clip(score, 300, 850)
        
        # Generate explanation
        explanation = credit_analyzer.generate_explanation(features, score, feature_importance)
        
        return {
            "ticker": request.ticker,
            "timestamp": datetime.now().isoformat(),
            "analysis": explanation,
            "features": features
        }
        
    except Exception as e:
        logger.error(f"Error predicting score for {request.ticker}: {e}")
        raise HTTPException(status_code=500, detail="Failed to generate credit score")

@app.post("/api/historical")
async def get_historical_trends(request: HistoricalRequest):
    """Get historical score trends"""
    try:
        # Get historical stock data
        with engine.connect() as conn:
            query = text("""
                SELECT date, close, volume, returns, volatility 
                FROM stock_prices 
                WHERE ticker = :ticker 
                AND date >= :start_date 
                ORDER BY date
            """)
            
            start_date = (datetime.now() - timedelta(days=request.days)).date()
            result = conn.execute(query, {"ticker": request.ticker, "start_date": start_date})
            
            historical_data = []
            for row in result.fetchall():
                historical_data.append({
                    "date": row.date.isoformat() if row.date else None,
                    "price": float(row.close) if row.close else None,
                    "volume": int(row.volume) if row.volume else None,
                    "returns": float(row.returns) if row.returns else None,
                    "volatility": float(row.volatility) if row.volatility else None
                })
        
        return {
            "ticker": request.ticker,
            "period_days": request.days,
            "data": historical_data
        }
        
    except Exception as e:
        logger.error(f"Error getting historical data for {request.ticker}: {e}")
        raise HTTPException(status_code=500, detail="Failed to retrieve historical data")

@app.get("/api/dashboard/summary")
async def get_dashboard_summary():
    """Get dashboard summary statistics"""
    try:
        with engine.connect() as conn:
            # Get latest data summary
            stock_count = conn.execute(text("SELECT COUNT(DISTINCT ticker) FROM stock_prices")).scalar()
            latest_update = conn.execute(text("SELECT MAX(date) FROM stock_prices")).scalar()
            news_count = conn.execute(text("SELECT COUNT(*) FROM news_articles WHERE published_at >= date('now', '-7 days')")).scalar()
            
        return {
            "total_companies": stock_count or 0,
            "latest_update": latest_update.isoformat() if latest_update else None,
            "recent_news": news_count or 0,
            "model_info": {
                "model_type": model_data['model_metrics']['model_type'] if model_data else "Unknown",
                "accuracy": round(model_data['model_metrics']['test_r2'], 3) if model_data else 0,
                "last_trained": model_data['training_date'].isoformat() if model_data else None
            }
        }
        
    except Exception as e:
        logger.error(f"Error getting dashboard summary: {e}")
        raise HTTPException(status_code=500, detail="Failed to get dashboard summary")

async def get_latest_features(ticker: str) -> Dict:
    """Get latest features for a ticker"""
    try:
        with engine.connect() as conn:
            # Get latest stock data
            stock_query = text("""
                SELECT * FROM stock_prices 
                WHERE ticker = :ticker 
                ORDER BY date DESC 
                LIMIT 1
            """)
            stock_result = conn.execute(stock_query, {"ticker": ticker}).fetchone()
            
            if not stock_result:
                return {}
            
            # Get latest macro data
            macro_query = text("SELECT * FROM macro_data ORDER BY date DESC LIMIT 1")
            macro_result = conn.execute(macro_query).fetchone()
            
            # Get recent news sentiment
            news_query = text("""
                SELECT AVG(sentiment_score) as avg_sentiment, COUNT(*) as news_count
                FROM news_articles 
                WHERE ticker = :ticker 
                AND published_at >= date('now', '-30 days')
            """)
            news_result = conn.execute(news_query, {"ticker": ticker}).fetchone()
            
            # Get financial metrics
            financial_query = text("""
                SELECT * FROM financial_metrics 
                WHERE ticker = :ticker 
                ORDER BY report_date DESC 
                LIMIT 1
            """)
            financial_result = conn.execute(financial_query, {"ticker": ticker}).fetchone()
            
            # Combine features
            features = {}
            
            # Stock features
            if stock_result:
                features.update({
                    'current_price': stock_result.close or 100,
                    'price_volatility': stock_result.volatility or 0.2,
                    'rsi': stock_result.rsi or 50,
                    'returns': stock_result.returns or 0,
                })
            
            # Calculate price changes (simplified)
            price_change_query = text("""
                SELECT close FROM stock_prices 
                WHERE ticker = :ticker 
                ORDER BY date DESC 
                LIMIT 21
            """)
            price_history = conn.execute(price_change_query, {"ticker": ticker}).fetchall()
            
            if len(price_history) >= 6:
                current_price = price_history[0].close
                price_5d = price_history[5].close
                features['price_change_5d'] = (current_price - price_5d) / price_5d if price_5d else 0
            else:
                features['price_change_5d'] = 0
                
            if len(price_history) >= 21:
                price_20d = price_history[20].close
                features['price_change_20d'] = (current_price - price_20d) / price_20d if price_20d else 0
            else:
                features['price_change_20d'] = 0
            
            # Macro features
            if macro_result:
                features.update({
                    'treasury_10y': macro_result.treasury_10y_rate or 2.5,
                    'vix': macro_result.vix_close or 20,
                    'fed_funds_rate': macro_result.fed_funds_rate or 2.0,
                    'unemployment_rate': macro_result.unemployment_rate or 5.0,
                })
            
            # News sentiment features
            if news_result:
                features.update({
                    'avg_sentiment': news_result.avg_sentiment or 0,
                    'news_volume': news_result.news_count or 0,
                })
            else:
                features.update({
                    'avg_sentiment': 0,
                    'news_volume': 0,
                })
            
            # Financial features
            if financial_result:
                features.update({
                    'pe_ratio': financial_result.pe_ratio or 20,
                    'market_cap': financial_result.market_cap or 1e9,
                    'debt_to_equity': financial_result.debt_to_equity or 0.5,
                    'current_ratio': financial_result.current_ratio or 1.5,
                    'revenue': financial_result.revenue or 1e9,
                    'net_income': financial_result.net_income or 1e8,
                })
                
                # Calculate derived features
                features['profit_margin'] = features['net_income'] / features['revenue'] if features['revenue'] > 0 else 0.1
                features['market_cap_billions'] = features['market_cap'] / 1e9
                
            return features
            
    except Exception as e:
        logger.error(f"Error getting features for {ticker}: {e}")
        return {}

# Mount static files for dashboard
app.mount("/static", StaticFiles(directory="static", html=True), name="static")

@app.get("/dashboard")
async def serve_dashboard():
    """Serve the dashboard HTML"""
    return FileResponse("static/dashboard.html")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)