import os
import pandas as pd
import yfinance as yf
import requests
from sqlalchemy import create_engine, text
from dotenv import load_dotenv
from datetime import datetime, timedelta
import pandas_datareader.data as web
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
from textblob import TextBlob
import warnings
warnings.filterwarnings('ignore')

# Configure logging for better monitoring
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('data_ingestion.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class CreditDataPipeline:
    """Enhanced data ingestion pipeline with fault tolerance and better features"""
    
    def __init__(self):
        # Load environment variables
        load_dotenv()
        
        # Configuration
        self.tickers = ["AAPL", "TSLA", "JNJ", "JPM", "XOM", "MSFT", "GOOGL", "AMZN"]
        self.news_api_key = os.getenv("NEWS_API_KEY")
        
        if not self.news_api_key:
            raise ValueError("NEWS_API_KEY not found in .env file. Please add it.")
        
        # Database setup
        self.database_url = "sqlite:///credit_data.db"
        self.engine = create_engine(self.database_url)
        
        # Initialize database
        self._create_tables()
    
    def _create_tables(self):
        """Create database tables with proper schema"""
        try:
            with self.engine.connect() as conn:
                # Enhanced stock prices table
                conn.execute(text("""
                    CREATE TABLE IF NOT EXISTS stock_prices (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        date DATE NOT NULL,
                        ticker VARCHAR(10) NOT NULL,
                        open REAL,
                        high REAL,
                        low REAL,
                        close REAL,
                        volume BIGINT,
                        adj_close REAL,
                        returns REAL,
                        volatility REAL,
                        rsi REAL,
                        sma_20 REAL,
                        sma_50 REAL,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        UNIQUE(date, ticker)
                    )
                """))
                
                # Enhanced news table with sentiment
                conn.execute(text("""
                    CREATE TABLE IF NOT EXISTS news_articles (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        ticker VARCHAR(10) NOT NULL,
                        published_at TIMESTAMP NOT NULL,
                        title TEXT NOT NULL,
                        source VARCHAR(100),
                        sentiment_score REAL,
                        sentiment_label VARCHAR(20),
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    )
                """))
                
                # Enhanced macro data table
                conn.execute(text("""
                    CREATE TABLE IF NOT EXISTS macro_data (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        date DATE NOT NULL UNIQUE,
                        treasury_10y_rate REAL,
                        vix_close REAL,
                        fed_funds_rate REAL,
                        unemployment_rate REAL,
                        cpi_all_urban REAL,
                        gdp REAL,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    )
                """))
                
                # Financial metrics table
                conn.execute(text("""
                    CREATE TABLE IF NOT EXISTS financial_metrics (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        ticker VARCHAR(10) NOT NULL,
                        report_date DATE,
                        pe_ratio REAL,
                        market_cap REAL,
                        debt_to_equity REAL,
                        current_ratio REAL,
                        revenue REAL,
                        net_income REAL,
                        total_assets REAL,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        UNIQUE(ticker, report_date)
                    )
                """))
                
                conn.commit()
                logger.info("Database tables created successfully")
        except Exception as e:
            logger.error(f"Error creating tables: {e}")
            raise
    
    def fetch_enhanced_stock_data(self):
        """Fetch stock data with technical indicators"""
        logger.info("Fetching enhanced stock data...")
        
        def get_stock_data(ticker):
            """Fetch data for a single ticker"""
            try:
                logger.info(f"Fetching data for {ticker}")
                
                # Get 2 years of data for better technical indicators
                stock = yf.Ticker(ticker)
                data = stock.history(period="2y", auto_adjust=True)
                
                if data.empty:
                    logger.warning(f"No data found for {ticker}")
                    return pd.DataFrame()
                
                # Calculate technical indicators
                data['Returns'] = data['Close'].pct_change()
                data['Volatility'] = data['Returns'].rolling(window=20).std() * np.sqrt(252)
                data['SMA_20'] = data['Close'].rolling(window=20).mean()
                data['SMA_50'] = data['Close'].rolling(window=50).mean()
                data['RSI'] = self._calculate_rsi(data['Close'])
                
                # Add ticker and prepare for database
                data['Ticker'] = ticker
                data.reset_index(inplace=True)
                data.columns = data.columns.str.lower()
                
                # Rename columns to match database schema
                data = data.rename(columns={'adj close': 'adj_close'})
                
                logger.info(f"Successfully processed {len(data)} rows for {ticker}")
                return data
                
            except Exception as e:
                logger.error(f"Error fetching data for {ticker}: {e}")
                return pd.DataFrame()
        
        # Use parallel processing for faster data collection
        all_data = []
        with ThreadPoolExecutor(max_workers=4) as executor:
            future_to_ticker = {executor.submit(get_stock_data, ticker): ticker 
                               for ticker in self.tickers}
            
            for future in as_completed(future_to_ticker):
                ticker = future_to_ticker[future]
                try:
                    data = future.result()
                    if not data.empty:
                        all_data.append(data)
                except Exception as e:
                    logger.error(f"Error processing {ticker}: {e}")
        
        if all_data:
            combined_data = pd.concat(all_data, ignore_index=True)
            logger.info(f"Successfully fetched stock data for {len(all_data)} tickers")
            return combined_data
        else:
            logger.error("No stock data could be fetched")
            return pd.DataFrame()
    
    def _calculate_rsi(self, prices, window=14):
        """Calculate Relative Strength Index"""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi
    
    def fetch_enhanced_macro_data(self):
        """Fetch comprehensive macroeconomic data"""
        logger.info("Fetching enhanced macroeconomic data...")
        
        try:
            start_date = '2020-01-01'
            macro_symbols = {
                'DGS10': 'treasury_10y_rate',
                'VIXCLS': 'vix_close', 
                'FEDFUNDS': 'fed_funds_rate',
                'UNRATE': 'unemployment_rate',
                'CPIAUCSL': 'cpi_all_urban',
                'GDP': 'gdp'
            }
            
            # Fetch data with retry logic
            for attempt in range(3):
                try:
                    macro_data = web.DataReader(list(macro_symbols.keys()), 'fred', start_date)
                    break
                except Exception as e:
                    if attempt == 2:
                        raise e
                    logger.warning(f"FRED API attempt {attempt + 1} failed, retrying...")
                    time.sleep(2)
            
            # Rename columns
            macro_data.rename(columns=macro_symbols, inplace=True)
            
            # Handle missing data
            macro_data = macro_data.fillna(method='ffill').fillna(method='bfill')
            
            macro_data.reset_index(inplace=True)
            macro_data.rename(columns={'DATE': 'date'}, inplace=True)
            
            logger.info(f"Successfully fetched {len(macro_data)} rows of macro data")
            return macro_data
            
        except Exception as e:
            logger.error(f"Error fetching macro data: {e}")
            # Return empty DataFrame if fetch fails
            return pd.DataFrame()
    
    def fetch_news_with_sentiment(self):
        """Fetch news data with sentiment analysis"""
        logger.info("Fetching news data with sentiment analysis...")
        
        all_news = []
        from_date = (datetime.now() - timedelta(days=30)).strftime('%Y-%m-%d')
        
        # Company name mapping for better search results
        company_names = {
            'AAPL': 'Apple Inc',
            'TSLA': 'Tesla',
            'JNJ': 'Johnson & Johnson',
            'JPM': 'JPMorgan Chase',
            'XOM': 'ExxonMobil',
            'MSFT': 'Microsoft',
            'GOOGL': 'Google Alphabet',
            'AMZN': 'Amazon'
        }
        
        for ticker in self.tickers:
            try:
                logger.info(f"Fetching news for {ticker}")
                
                # Use company name for better search results
                search_query = company_names.get(ticker, ticker)
                
                url = (f'https://newsapi.org/v2/everything?'
                       f'q="{search_query}"&'
                       f'from={from_date}&'
                       f'sortBy=publishedAt&'
                       f'pageSize=50&'
                       f'language=en&'
                       f'apiKey={self.news_api_key}')
                
                response = requests.get(url, timeout=30)
                
                if response.status_code == 429:  # Rate limit
                    logger.warning("Rate limit hit, waiting...")
                    time.sleep(60)
                    continue
                    
                if response.status_code != 200:
                    logger.warning(f"Failed to fetch news for {ticker}. Status: {response.status_code}")
                    continue
                
                articles = response.json().get("articles", [])
                
                for article in articles:
                    title = article.get("title")
                    if title and title != "[Removed]" and len(title.strip()) > 10:
                        # Perform sentiment analysis
                        sentiment = TextBlob(title).sentiment
                        
                        # Classify sentiment
                        if sentiment.polarity > 0.1:
                            sentiment_label = 'positive'
                        elif sentiment.polarity < -0.1:
                            sentiment_label = 'negative'
                        else:
                            sentiment_label = 'neutral'
                        
                        all_news.append({
                            "ticker": ticker,
                            "published_at": article["publishedAt"],
                            "title": title,
                            "source": article["source"]["name"],
                            "sentiment_score": round(sentiment.polarity, 3),
                            "sentiment_label": sentiment_label
                        })
                
                # Rate limiting to be respectful to the API
                time.sleep(1)
                
            except Exception as e:
                logger.error(f"Error fetching news for {ticker}: {e}")
                continue
        
        if all_news:
            news_df = pd.DataFrame(all_news)
            news_df['published_at'] = pd.to_datetime(news_df['published_at'])
            
            logger.info(f"Successfully fetched {len(news_df)} news articles with sentiment")
            return news_df
        else:
            logger.warning("No news data could be fetched")
            return pd.DataFrame()
    
    def fetch_financial_metrics(self):
        """Fetch key financial metrics for fundamental analysis"""
        logger.info("Fetching financial metrics...")
        
        all_metrics = []
        
        for ticker in self.tickers:
            try:
                logger.info(f"Fetching financial metrics for {ticker}")
                
                stock = yf.Ticker(ticker)
                info = stock.info
                
                # Extract key financial metrics
                metrics = {
                    'ticker': ticker,
                    'report_date': datetime.now().date(),
                    'pe_ratio': info.get('trailingPE'),
                    'market_cap': info.get('marketCap'),
                    'debt_to_equity': info.get('debtToEquity'),
                    'current_ratio': info.get('currentRatio'),
                    'revenue': info.get('totalRevenue'),
                    'net_income': info.get('netIncomeToCommon'),
                    'total_assets': info.get('totalAssets')
                }
                
                all_metrics.append(metrics)
                time.sleep(0.5)  # Rate limiting
                
            except Exception as e:
                logger.error(f"Error fetching financial metrics for {ticker}: {e}")
                continue
        
        if all_metrics:
            metrics_df = pd.DataFrame(all_metrics)
            logger.info(f"Successfully fetched financial metrics for {len(metrics_df)} companies")
            return metrics_df
        else:
            logger.warning("No financial metrics could be fetched")
            return pd.DataFrame()
    
    def save_to_database(self, df, table_name):
        """Save data to database with error handling"""
        if df.empty:
            logger.warning(f"No data to save for {table_name}")
            return
        
        try:
            # Use upsert logic for some tables
            if table_name in ['stock_prices', 'macro_data', 'financial_metrics']:
                df.to_sql(table_name, self.engine, if_exists='replace', index=False)
            else:
                df.to_sql(table_name, self.engine, if_exists='append', index=False)
            
            logger.info(f"Successfully saved {len(df)} rows to {table_name}")
            
            # Log data quality info
            logger.info(f"Data quality for {table_name}:")
            logger.info(f"  - Columns: {list(df.columns)}")
            logger.info(f"  - Missing values: {df.isnull().sum().sum()}")
            logger.info(f"  - Date range: {df.iloc[0].get('date', 'N/A')} to {df.iloc[-1].get('date', 'N/A')}")
            
        except Exception as e:
            logger.error(f"Error saving {table_name}: {e}")
            raise
    
    def run_pipeline(self):
        """Execute the complete data ingestion pipeline"""
        logger.info("=== Starting Enhanced Data Ingestion Pipeline ===")
        start_time = datetime.now()
        
        try:
            # Step 1: Fetch stock data
            logger.info("Step 1: Fetching stock data...")
            stock_df = self.fetch_enhanced_stock_data()
            
            # Step 2: Fetch macro data  
            logger.info("Step 2: Fetching macroeconomic data...")
            macro_df = self.fetch_enhanced_macro_data()
            
            # Step 3: Fetch news data
            logger.info("Step 3: Fetching news data...")
            news_df = self.fetch_news_with_sentiment()
            
            # Step 4: Fetch financial metrics
            logger.info("Step 4: Fetching financial metrics...")
            metrics_df = self.fetch_financial_metrics()
            
            # Step 5: Save all data
            logger.info("Step 5: Saving data to database...")
            
            if not stock_df.empty:
                self.save_to_database(stock_df, "stock_prices")
            
            if not macro_df.empty:
                self.save_to_database(macro_df, "macro_data")
                
            if not news_df.empty:
                self.save_to_database(news_df, "news_articles")
                
            if not metrics_df.empty:
                self.save_to_database(metrics_df, "financial_metrics")
            
            # Pipeline summary
            end_time = datetime.now()
            duration = (end_time - start_time).total_seconds()
            
            logger.info("=== Pipeline Completed Successfully ===")
            logger.info(f"Total execution time: {duration:.2f} seconds")
            logger.info(f"Stock data: {len(stock_df)} rows")
            logger.info(f"Macro data: {len(macro_df)} rows") 
            logger.info(f"News data: {len(news_df)} rows")
            logger.info(f"Financial metrics: {len(metrics_df)} rows")
            
            return True
            
        except Exception as e:
            logger.error(f"Pipeline failed: {e}")
            return False

# Main execution
if __name__ == "__main__":
    try:
        pipeline = CreditDataPipeline()
        success = pipeline.run_pipeline()
        
        if success:
            print("✅ Data ingestion completed successfully!")
        else:
            print("❌ Data ingestion failed!")
            
    except Exception as e:
        logger.error(f"Critical error: {e}")
        print(f"❌ Critical error: {e}")