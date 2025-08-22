import pandas as pd
import numpy as np
from sqlalchemy import create_engine
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import joblib
import logging
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class CreditScoringModel:
    """
    Credit scoring model with explainability features
    """
    
    def __init__(self, database_url="sqlite:///credit_data.db"):
        self.engine = create_engine(database_url)
        self.model = None
        self.scaler = StandardScaler()
        self.feature_names = []
        self.feature_importance = {}
        
        # Credit score mapping
        self.credit_ranges = {
            'Excellent': (750, 850),
            'Good': (700, 749), 
            'Fair': (650, 699),
            'Poor': (600, 649),
            'Very Poor': (300, 599)
        }
        
    def load_data_from_db(self):
        """Load and merge all data from database"""
        logger.info("Loading data from database...")
        
        try:
            # Load all tables
            stock_data = pd.read_sql("SELECT * FROM stock_prices", self.engine)
            macro_data = pd.read_sql("SELECT * FROM macro_data", self.engine)
            news_data = pd.read_sql("SELECT * FROM news_articles", self.engine)
            financial_data = pd.read_sql("SELECT * FROM financial_metrics", self.engine)
            
            logger.info(f"Loaded data - Stock: {len(stock_data)}, Macro: {len(macro_data)}, News: {len(news_data)}, Financial: {len(financial_data)}")
            
            return stock_data, macro_data, news_data, financial_data
            
        except Exception as e:
            logger.error(f"Error loading data: {e}")
            raise
    
    def create_features(self):
        """Create comprehensive features for each ticker"""
        logger.info("Creating features for credit scoring...")
        
        stock_data, macro_data, news_data, financial_data = self.load_data_from_db()
        
        # Convert date columns
        stock_data['date'] = pd.to_datetime(stock_data['date'])
        macro_data['date'] = pd.to_datetime(macro_data['date'])
        news_data['published_at'] = pd.to_datetime(news_data['published_at'])
        
        all_features = []
        
        for ticker in stock_data['ticker'].unique():
            logger.info(f"Processing features for {ticker}")
            
            # Get latest stock data for this ticker
            ticker_stock = stock_data[stock_data['ticker'] == ticker].copy()
            ticker_stock = ticker_stock.sort_values('date')
            
            if len(ticker_stock) < 50:  # Need minimum data
                logger.warning(f"Insufficient data for {ticker}")
                continue
            
            # Get latest data point
            latest_data = ticker_stock.iloc[-1]
            recent_data = ticker_stock.tail(20)  # Last 20 days
            
            # Stock-based features
            features = {
                'ticker': ticker,
                'date': latest_data['date'],
                
                # Price features
                'current_price': latest_data['close'],
                'price_change_1d': ticker_stock['close'].pct_change(1).iloc[-1],
                'price_change_5d': ticker_stock['close'].pct_change(5).iloc[-1],
                'price_change_20d': ticker_stock['close'].pct_change(20).iloc[-1],
                'price_volatility': recent_data['returns'].std() * np.sqrt(252) if 'returns' in recent_data.columns else 0.2,
                
                # Technical indicators
                'rsi': latest_data.get('rsi', 50),
                'price_vs_sma20': latest_data['close'] / latest_data.get('sma_20', latest_data['close']),
                'price_vs_sma50': latest_data['close'] / latest_data.get('sma_50', latest_data['close']),
                
                # Volume indicators
                'volume_trend': recent_data['volume'].pct_change().mean(),
                'volume_volatility': recent_data['volume'].pct_change().std(),
            }
            
            # Add macro data (latest available)
            if not macro_data.empty:
                latest_macro = macro_data.iloc[-1]
                features.update({
                    'treasury_10y': latest_macro.get('treasury_10y_rate', 2.5),
                    'vix': latest_macro.get('vix_close', 20),
                    'fed_funds_rate': latest_macro.get('fed_funds_rate', 2.0),
                    'unemployment_rate': latest_macro.get('unemployment_rate', 5.0),
                    'gdp_latest': latest_macro.get('gdp', 25000)
                })
            else:
                features.update({
                    'treasury_10y': 2.5,
                    'vix': 20,
                    'fed_funds_rate': 2.0,
                    'unemployment_rate': 5.0,
                    'gdp_latest': 25000
                })
            
            # Add sentiment features
            ticker_news = news_data[news_data['ticker'] == ticker]
            if not ticker_news.empty:
                recent_news = ticker_news[ticker_news['published_at'] >= (latest_data['date'] - timedelta(days=30))]
                features.update({
                    'avg_sentiment': recent_news['sentiment_score'].mean() if len(recent_news) > 0 else 0,
                    'sentiment_volatility': recent_news['sentiment_score'].std() if len(recent_news) > 0 else 0,
                    'news_volume': len(recent_news),
                    'positive_news_ratio': len(recent_news[recent_news['sentiment_score'] > 0.1]) / max(len(recent_news), 1)
                })
            else:
                features.update({
                    'avg_sentiment': 0,
                    'sentiment_volatility': 0,
                    'news_volume': 0,
                    'positive_news_ratio': 0.5
                })
            
            # Add financial metrics
            ticker_financial = financial_data[financial_data['ticker'] == ticker]
            if not ticker_financial.empty:
                latest_financial = ticker_financial.iloc[-1]
                features.update({
                    'pe_ratio': latest_financial.get('pe_ratio', 20),
                    'market_cap': latest_financial.get('market_cap', 1e9),
                    'debt_to_equity': latest_financial.get('debt_to_equity', 0.5),
                    'current_ratio': latest_financial.get('current_ratio', 1.5),
                    'revenue': latest_financial.get('revenue', 1e9),
                    'net_income': latest_financial.get('net_income', 1e8)
                })
            else:
                features.update({
                    'pe_ratio': 20,
                    'market_cap': 1e9,
                    'debt_to_equity': 0.5,
                    'current_ratio': 1.5,
                    'revenue': 1e9,
                    'net_income': 1e8
                })
            
            # Calculate derived ratios
            features['debt_to_assets'] = features['debt_to_equity'] / (1 + features['debt_to_equity'])
            features['profit_margin'] = features['net_income'] / features['revenue'] if features['revenue'] > 0 else 0.1
            features['market_cap_billions'] = features['market_cap'] / 1e9
            
            all_features.append(features)
        
        features_df = pd.DataFrame(all_features)
        logger.info(f"Created features for {len(features_df)} companies")
        
        return features_df
    
    def create_synthetic_credit_scores(self, features_df):
        """Create realistic synthetic credit scores based on financial health"""
        logger.info("Creating synthetic credit scores...")
        
        scores = []
        
        for _, row in features_df.iterrows():
            # Base score
            base_score = 600
            
            # Market performance factors (±100 points)
            market_score = 0
            if row['price_change_20d'] > 0.1:  # Strong performance
                market_score += 30
            elif row['price_change_20d'] < -0.2:  # Poor performance
                market_score -= 50
            
            # Volatility penalty (higher volatility = lower score)
            volatility_penalty = min(row['price_volatility'] * 100, 80)
            market_score -= volatility_penalty
            
            # Fundamental analysis (±120 points)
            fundamental_score = 0
            
            # P/E ratio assessment
            if 10 <= row['pe_ratio'] <= 25:  # Reasonable valuation
                fundamental_score += 40
            elif row['pe_ratio'] > 50:  # Overvalued
                fundamental_score -= 30
            elif row['pe_ratio'] < 5:  # Potentially distressed
                fundamental_score -= 50
            
            # Debt assessment
            if row['debt_to_equity'] < 0.3:  # Low debt
                fundamental_score += 30
            elif row['debt_to_equity'] > 1.5:  # High debt
                fundamental_score -= 40
            
            # Profitability
            if row['profit_margin'] > 0.15:  # Highly profitable
                fundamental_score += 35
            elif row['profit_margin'] < 0:  # Unprofitable
                fundamental_score -= 60
            
            # Liquidity
            if row['current_ratio'] > 2:  # Strong liquidity
                fundamental_score += 20
            elif row['current_ratio'] < 1:  # Liquidity concerns
                fundamental_score -= 35
            
            # Macro environment (±50 points)
            macro_score = 0
            if row['vix'] > 30:  # High market stress
                macro_score -= 25
            elif row['vix'] < 15:  # Low market stress
                macro_score += 15
            
            if row['unemployment_rate'] > 7:  # Economic stress
                macro_score -= 20
            elif row['unemployment_rate'] < 4:  # Strong economy
                macro_score += 15
            
            # Sentiment factors (±30 points)
            sentiment_score = 0
            if row['avg_sentiment'] > 0.2:  # Very positive
                sentiment_score += 20
            elif row['avg_sentiment'] < -0.2:  # Very negative
                sentiment_score -= 25
            
            if row['news_volume'] > 20:  # High attention (could be good or bad)
                sentiment_score += 5 if row['avg_sentiment'] > 0 else -5
            
            # Company size factor (±20 points)
            size_score = 0
            if row['market_cap_billions'] > 100:  # Large cap stability
                size_score += 15
            elif row['market_cap_billions'] < 2:  # Small cap risk
                size_score -= 10
            
            # Calculate final score
            final_score = base_score + market_score + fundamental_score + macro_score + sentiment_score + size_score
            
            # Ensure score is within valid range
            final_score = max(300, min(850, final_score))
            scores.append(final_score)
        
        
        features_df['credit_score'] = scores
        
        # Add credit rating categories
        def get_credit_rating(score):
            for rating, (min_score, max_score) in self.credit_ranges.items():
                if min_score <= score <= max_score:
                    return rating
            return 'Unknown'
        
        features_df['credit_rating'] = features_df['credit_score'].apply(get_credit_rating)
        
        logger.info(f"Generated credit scores - Range: {min(scores):.1f} to {max(scores):.1f}")
        logger.info(f"Rating distribution:\n{features_df['credit_rating'].value_counts()}")
        
        return features_df
    
    def train_model(self):
        """Train the credit scoring model"""
        logger.info("Training credit scoring model...")
        
        # Create features and target
        features_df = self.create_features()
        features_df = self.create_synthetic_credit_scores(features_df)
        
        # Prepare features (exclude non-feature columns)
        exclude_cols = ['ticker', 'date', 'credit_score', 'credit_rating']
        feature_cols = [col for col in features_df.columns if col not in exclude_cols]
        
        X = features_df[feature_cols].fillna(0)
        y = features_df['credit_score']
        
        self.feature_names = feature_cols
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train models and select best
        models = {
            'GradientBoosting': GradientBoostingRegressor(n_estimators=100, max_depth=6, random_state=42),
            'RandomForest': RandomForestRegressor(n_estimators=100, max_depth=8, random_state=42)
        }
        
        best_model = None
        best_score = float('inf')
        
        for name, model in models.items():
            # Cross-validation
            cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='neg_mean_squared_error')
            avg_score = -cv_scores.mean()
            
            logger.info(f"{name} CV RMSE: {avg_score:.2f} (±{cv_scores.std():.2f})")
            
            if avg_score < best_score:
                best_score = avg_score
                best_model = model
                best_model_name = name
        
        # Train best model
        self.model = best_model
        self.model.fit(X_train_scaled, y_train)
        
        # Evaluate
        train_pred = self.model.predict(X_train_scaled)
        test_pred = self.model.predict(X_test_scaled)
        
        train_rmse = np.sqrt(mean_squared_error(y_train, train_pred))
        test_rmse = np.sqrt(mean_squared_error(y_test, test_pred))
        test_r2 = r2_score(y_test, test_pred)
        test_mae = mean_absolute_error(y_test, test_pred)
        
        logger.info(f"Best Model: {best_model_name}")
        logger.info(f"Train RMSE: {train_rmse:.2f}")
        logger.info(f"Test RMSE: {test_rmse:.2f}")
        logger.info(f"Test R²: {test_r2:.3f}")
        logger.info(f"Test MAE: {test_mae:.2f}")
        
        # Store feature importance
        if hasattr(self.model, 'feature_importances_'):
            self.feature_importance = dict(zip(self.feature_names, self.model.feature_importances_))
        
        # Save model
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'feature_names': self.feature_names,
            'feature_importance': self.feature_importance,
            'model_metrics': {
                'train_rmse': train_rmse,
                'test_rmse': test_rmse,
                'test_r2': test_r2,
                'test_mae': test_mae,
                'model_type': best_model_name
            },
            'training_date': datetime.now(),
            'credit_ranges': self.credit_ranges
        }
        
        joblib.dump(model_data, 'credit_scoring_model.pkl')
        logger.info("Model saved to credit_scoring_model.pkl")
        
        return features_df
    
    def predict_credit_score(self, ticker):
        """Predict credit score for a specific ticker"""
        if self.model is None:
            try:
                model_data = joblib.load('credit_scoring_model.pkl')
                self.model = model_data['model']
                self.scaler = model_data['scaler'] 
                self.feature_names = model_data['feature_names']
                self.feature_importance = model_data['feature_importance']
            except:
                raise ValueError("No trained model found. Please run train_model() first.")
        
        # Create features for the specific ticker
        features_df = self.create_features()
        ticker_data = features_df[features_df['ticker'] == ticker]
        
        if ticker_data.empty:
            raise ValueError(f"No data found for ticker {ticker}")
        
        # Prepare features
        exclude_cols = ['ticker', 'date']
        feature_cols = [col for col in ticker_data.columns if col not in exclude_cols and col in self.feature_names]
        
        X = ticker_data[feature_cols].fillna(0)
        X_scaled = self.scaler.transform(X)
        
        # Make prediction
        credit_score = self.model.predict(X_scaled)[0]
        credit_score = np.clip(credit_score, 300, 850)
        
        # Get rating
        credit_rating = 'Unknown'
        for rating, (min_score, max_score) in self.credit_ranges.items():
            if min_score <= credit_score <= max_score:
                credit_rating = rating
                break
        
        return {
            'ticker': ticker,
            'credit_score': round(credit_score, 1),
            'credit_rating': credit_rating,
            'prediction_date': datetime.now(),
            'features_used': ticker_data[feature_cols].to_dict('records')[0]
        }

if __name__ == "__main__":
    try:
        model = CreditScoringModel()
        logger.info("Starting model training...")
        
        features_df = model.train_model()
        logger.info("✅ Model training completed successfully!")
        
        # Test prediction on first ticker
        if not features_df.empty:
            test_ticker = features_df['ticker'].iloc[0]
            result = model.predict_credit_score(test_ticker)
            logger.info(f"Test prediction for {test_ticker}: {result['credit_score']} ({result['credit_rating']})")
        
    except Exception as e:
        logger.error(f"❌ Model training failed: {e}")
        raise