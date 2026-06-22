import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext
import threading
import webbrowser
import requests
import json
from datetime import datetime, timedelta
import time
import pandas as pd
from typing import List, Dict, Tuple
import re
import yfinance as yf
import feedparser
from bs4 import BeautifulSoup
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from sklearn.preprocessing import MinMaxScaler

# FinBERT 和 transforms 导入
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
import torch

class FinBERTStockAnalyzer:
    def __init__(self):
        
        # 初始化 FinBERT 模型
        self.setup_finbert()
    
    def setup_finbert(self):
        #初始化 FinBERT 模型以进行金融情绪分析
        try:
            model_name = "ProsusAI/finbert"
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
            
            self.sentiment_pipeline = pipeline(
                "sentiment-analysis",
                model=self.model,
                tokenizer=self.tokenizer,
                device=0 if torch.cuda.is_available() else -1
            )
            
        except Exception as e:
            print(f"Error loading FinBERT: {e}")
            self.sentiment_pipeline = pipeline(
                "sentiment-analysis",
                model="nlptown/bert-base-multilingual-uncased-sentiment",
                device=0 if torch.cuda.is_available() else -1
            )
    
    def get_free_news_yahoo(self, symbol: str) -> List[Dict]:
        """从 Yahoo Finance RSS feed 获取免费新闻"""
        news_articles = []
        try:
            rss_url = f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={symbol}&region=US&lang=en-US"
            feed = feedparser.parse(rss_url)
            
            for entry in feed.entries[:40]:
                article = {
                    'title': entry.title,
                    'summary': entry.get('summary', ''),
                    'published': entry.get('published', ''),
                    'link': entry.get('link', ''),
                    'source': 'Yahoo Finance'
                }
                news_articles.append(article)
                
        except Exception as e:
            print(f"Error fetching Yahoo Finance news: {e}")
        
        return news_articles
    
    def get_free_news_marketwatch(self, symbol: str) -> List[Dict]:
        """从 MarketWatch RSS 源获取新闻"""
        news_articles = []
        try:
            rss_url = f"http://feeds.marketwatch.com/marketwatch/StockPulse?symbol={symbol}"
            feed = feedparser.parse(rss_url)
            
            for entry in feed.entries[:30]:
                article = {
                    'title': entry.title,
                    'summary': entry.get('summary', ''),
                    'published': entry.get('published', ''),
                    'link': entry.get('link', ''),
                    'source': 'MarketWatch'
                }
                news_articles.append(article)
                
        except Exception as e:
            print(f"Error fetching MarketWatch news: {e}")
        
        return news_articles
    
    def get_general_market_news(self) -> List[Dict]:
        """从 RSS 源获取一般市场新闻"""
        news_articles = []
        rss_feeds = [
            "https://feeds.finance.yahoo.com/rss/2.0/headline?s=%5EGSPC&region=US&lang=en-US",
            "http://feeds.marketwatch.com/marketwatch/marketpulse",
            "https://www.cnbc.com/id/100003114/device/rss/rss.html"
        ]
        
        for feed_url in rss_feeds:
            try:
                feed = feedparser.parse(feed_url)
                for entry in feed.entries[:20]:
                    article = {
                        'title': entry.title,
                        'summary': entry.get('summary', ''),
                        'published': entry.get('published', ''),
                        'link': entry.get('link', ''),
                        'source': 'General Market'
                    }
                    news_articles.append(article)
            except Exception as e:
                continue
        
        return news_articles
    
    def get_stock_data_yfinance(self, symbol: str, period: str = "2y") -> Dict:
        """使用 yfinance 获取股票数据"""
        try:
            ticker = yf.Ticker(symbol)
            hist = ticker.history(period=period)
            info = ticker.info
            
            return {
                'history': hist,
                'info': info,
                'current_price': hist['Close'][-1] if not hist.empty else None
            }
        except Exception as e:
            print(f"Error fetching stock data: {e}")
            return {}
    
    def analyze_finbert_sentiment(self, text: str) -> Tuple[float, str, float]:
        """使用 FinBERT 分析情绪"""
        if not text.strip():
            return 0.0, "neutral", 0.0
        
        try:
            max_length = 512
            if len(text) > max_length:
                text = text[:max_length]
            
            result = self.sentiment_pipeline(text)[0]
            
            label = result['label'].lower()
            confidence = result['score']
            
            if 'positive' in label:
                sentiment_score = confidence
            elif 'negative' in label:
                sentiment_score = -confidence
            else:
                sentiment_score = 0.0
            
            return sentiment_score, label, confidence
            
        except Exception as e:
            print(f"Error in sentiment analysis: {e}")
            return 0.0, "neutral", 0.0
    
    def calculate_technical_indicators(self, stock_data: Dict) -> Dict:
        """计算基本技术指标"""
        if 'history' not in stock_data or stock_data['history'].empty:
            return {}
        
        df = stock_data['history']
        indicators = {}
        
        try:
            if len(df) >= 5:
                indicators['momentum_5d'] = (df['Close'][-1] - df['Close'][-5]) / df['Close'][-5]
            
            if len(df) >= 10:
                indicators['momentum_10d'] = (df['Close'][-1] - df['Close'][-10]) / df['Close'][-10]
            
            if len(df) >= 20:
                indicators['sma_20'] = df['Close'][-20:].mean()
                indicators['price_vs_sma20'] = (df['Close'][-1] - indicators['sma_20']) / indicators['sma_20']
            
            if len(df) >= 10:
                recent_volume = df['Volume'][-5:].mean()
                avg_volume = df['Volume'][-20:].mean() if len(df) >= 20 else df['Volume'].mean()
                indicators['volume_ratio'] = recent_volume / avg_volume if avg_volume > 0 else 1
            
            if len(df) >= 10:
                returns = df['Close'].pct_change().dropna()
                indicators['volatility'] = returns.std()
                
        except Exception as e:
            print(f"Error calculating indicators: {e}")
        
        return indicators

    def stabilize_predicted_price(self, previous_actual: float, raw_predicted_price: float,
                                  max_daily_move: float = 0.025, blend_weight: float = 0.35) -> float:
        """Keep LSTM output close to the last actual close to reduce drift and spikes."""
        if previous_actual in (None, 0) or raw_predicted_price is None:
            return raw_predicted_price

        predicted_return = (float(raw_predicted_price) / float(previous_actual)) - 1
        predicted_return = float(np.clip(predicted_return, -max_daily_move, max_daily_move))

        # Blend the clipped return back toward the last actual close so the
        # forecast remains responsive without jumping unrealistically.
        stabilized_return = predicted_return * blend_weight
        return float(previous_actual * (1 + stabilized_return))

    def build_daily_sentiment_series(self, price_index, sentiment_results: List[Dict]) -> pd.Series:
        daily_scores = {}
        daily_weights = {}

        for article_data in sentiment_results:
            article = article_data.get('article', {})
            published = article.get('published', '')
            published_dt = pd.to_datetime(published, errors='coerce', utc=True)
            if pd.isna(published_dt):
                continue

            published_dt = published_dt.tz_convert(None).normalize()
            weighted_score = article_data.get('score', 0.0) * article_data.get('confidence', 0.0)
            weight = max(article_data.get('confidence', 0.0), 1e-6)
            daily_scores[published_dt] = daily_scores.get(published_dt, 0.0) + weighted_score
            daily_weights[published_dt] = daily_weights.get(published_dt, 0.0) + weight

        sentiment_values = []
        for date in price_index:
            normalized_date = pd.Timestamp(date).normalize()
            if normalized_date in daily_scores and daily_weights[normalized_date] > 0:
                sentiment_values.append(daily_scores[normalized_date] / daily_weights[normalized_date])
            else:
                sentiment_values.append(0.0)

        raw_sentiment = pd.Series(sentiment_values, index=price_index, dtype=float)

        # News impact can last beyond the exact publish date. Carry recent
        # sentiment forward so every trading day can learn from nearby news,
        # while still letting old sentiment fade back to neutral.
        carried_sentiment = raw_sentiment.replace(0.0, np.nan).ffill(limit=5).fillna(0.0)
        smoothed_sentiment = carried_sentiment.rolling(3, min_periods=1).mean()
        return smoothed_sentiment.clip(-1.0, 1.0)
    
    def lstm_predict_full(self, df, forecast_days=5):
        if df is None or df.empty:
            return None

        close_prices = df['Close'].astype(float).values
        if len(close_prices) < 25:
            return None

        returns = pd.Series(close_prices).pct_change().dropna().values.reshape(-1, 1)

        scaler = MinMaxScaler()
        scaled_returns = scaler.fit_transform(returns)

        X, y = [], []
        window = 20

        for i in range(window, len(scaled_returns)):
            X.append(scaled_returns[i-window:i])
            y.append(scaled_returns[i])

        X, y = np.array(X), np.array(y)

        if len(X) == 0:
            return None

        model = Sequential([
            LSTM(50, return_sequences=False, input_shape=(X.shape[1], 1)),
            Dense(1)
        ])

        model.compile(optimizer='adam', loss='mean_squared_error')
        model.fit(X, y, epochs=20, batch_size=16, verbose=0)

        # 🔥 Predict ALL points
        predicted_returns = scaler.inverse_transform(model.predict(X, verbose=0)).flatten()

        full_predictions = [None] * (window + 1)
        for return_idx, predicted_return in enumerate(predicted_returns, start=window):
            price_idx = return_idx + 1
            previous_actual = float(close_prices[price_idx - 1])
            clipped_return = float(np.clip(predicted_return, -0.025, 0.025))
            raw_prediction = previous_actual * (1 + clipped_return)
            stabilized_prediction = self.stabilize_predicted_price(
                previous_actual,
                raw_prediction,
                max_daily_move=0.025,
                blend_weight=0.35
            )
            full_predictions.append(stabilized_prediction)

        future_predictions = []
        future_window = scaled_returns[-window:].flatten().tolist()
        previous_price = float(close_prices[-1])

        for _ in range(forecast_days):
            next_input = np.array(future_window[-window:]).reshape(1, window, 1)
            next_prediction_scaled = model.predict(next_input, verbose=0)[0][0]
            future_window.append(next_prediction_scaled)
            predicted_return = float(
                scaler.inverse_transform(np.array([[next_prediction_scaled]]))[0][0]
            )
            clipped_return = float(np.clip(predicted_return, -0.025, 0.025))
            raw_next_prediction = previous_price * (1 + clipped_return)
            next_prediction = self.stabilize_predicted_price(
                previous_price,
                raw_next_prediction,
                max_daily_move=0.025,
                blend_weight=0.35
            )
            future_predictions.append(next_prediction)
            previous_price = next_prediction

        return {
            'historical_predictions': full_predictions,
            'next_prediction': future_predictions[0] if future_predictions else None,
            'future_predictions': future_predictions
        }

    def lstm_predict_with_sentiment(self, df, sentiment_series: pd.Series, forecast_days=5):
        if df is None or df.empty or sentiment_series is None:
            return None

        close_prices = df['Close'].astype(float)
        if len(close_prices) < 30:
            return None

        model_df = pd.DataFrame(index=df.index)
        model_df['return'] = close_prices.pct_change()
        base_sentiment = sentiment_series.reindex(df.index).ffill(limit=5).fillna(0.0)
        model_df['sentiment'] = base_sentiment
        model_df['sentiment_lag1'] = base_sentiment.shift(1).fillna(0.0)
        model_df['sentiment_3d'] = base_sentiment.rolling(3, min_periods=1).mean()
        model_df['sentiment_5d'] = base_sentiment.rolling(5, min_periods=1).mean()
        model_df['target_return'] = model_df['return'].shift(-1)
        model_df = model_df.dropna()

        if len(model_df) < 25:
            return None

        # Scale return and sentiment together so neither feature dominates
        # only because it naturally has a larger numeric range.
        feature_columns = ['return', 'sentiment', 'sentiment_lag1', 'sentiment_3d', 'sentiment_5d']
        features = model_df[feature_columns].values
        feature_scaler = MinMaxScaler()
        scaled_features = feature_scaler.fit_transform(features)

        target_scaler = MinMaxScaler(feature_range=(-1, 1))
        scaled_targets = target_scaler.fit_transform(model_df[['target_return']].values)

        X, y, anchor_dates = [], [], []
        window = 20

        for i in range(window - 1, len(model_df)):
            X.append(scaled_features[i - window + 1:i + 1])
            y.append(scaled_targets[i])
            anchor_dates.append(model_df.index[i])

        X, y = np.array(X), np.array(y)
        if len(X) == 0:
            return None

        model = Sequential([
            LSTM(64, return_sequences=True, input_shape=(X.shape[1], X.shape[2])),
            LSTM(32, return_sequences=False),
            Dense(1)
        ])

        model.compile(optimizer='adam', loss='mean_squared_error')
        model.fit(X, y, epochs=25, batch_size=16, verbose=0)

        predicted_returns = target_scaler.inverse_transform(model.predict(X, verbose=0)).flatten()
        full_predictions = [None] * len(df.index)

        for anchor_date, predicted_return in zip(anchor_dates, predicted_returns):
            anchor_loc = df.index.get_loc(anchor_date)
            if anchor_loc + 1 >= len(df.index):
                continue

            previous_actual = float(close_prices.iloc[anchor_loc])
            clipped_return = float(np.clip(predicted_return, -0.03, 0.03))
            raw_prediction = previous_actual * (1 + clipped_return)
            full_predictions[anchor_loc + 1] = self.stabilize_predicted_price(
                previous_actual,
                raw_prediction,
                max_daily_move=0.03,
                blend_weight=0.45
            )

        future_predictions = []
        feature_window = model_df[feature_columns].iloc[-window:].copy()
        previous_price = float(close_prices.iloc[-1])
        recent_sentiment = sentiment_series.tail(10) if len(sentiment_series) else pd.Series(dtype=float)
        recent_nonzero_sentiment = recent_sentiment[recent_sentiment != 0]
        latest_sentiment = (
            float(recent_nonzero_sentiment.mean())
            if not recent_nonzero_sentiment.empty
            else float(recent_sentiment.mean()) if not recent_sentiment.empty else 0.0
        )

        # The next-day forecast must see the latest available sentiment before
        # prediction, not only after the first future step is generated.
        feature_window.iloc[-1, feature_window.columns.get_loc('sentiment')] = latest_sentiment

        for _ in range(forecast_days):
            scaled_window = feature_scaler.transform(feature_window.values)
            next_input = np.array(scaled_window).reshape(1, window, len(feature_columns))
            predicted_return = float(
                target_scaler.inverse_transform(model.predict(next_input, verbose=0))[0][0]
            )
            clipped_return = float(np.clip(predicted_return, -0.03, 0.03))
            raw_next_prediction = previous_price * (1 + clipped_return)
            next_prediction = self.stabilize_predicted_price(
                previous_price,
                raw_next_prediction,
                max_daily_move=0.03,
                blend_weight=0.45
            )
            future_predictions.append(next_prediction)

            next_row = pd.DataFrame([{
                'return': clipped_return,
                'sentiment': latest_sentiment,
                'sentiment_lag1': feature_window['sentiment'].iloc[-1],
                'sentiment_3d': pd.concat([
                    feature_window['sentiment'].tail(2),
                    pd.Series([latest_sentiment])
                ]).mean(),
                'sentiment_5d': pd.concat([
                    feature_window['sentiment'].tail(4),
                    pd.Series([latest_sentiment])
                ]).mean()
            }], index=[feature_window.index[-1] + pd.tseries.offsets.BDay(1)])
            feature_window = pd.concat([feature_window.iloc[1:], next_row])
            previous_price = next_prediction

        return {
            'historical_predictions': full_predictions,
            'next_prediction': future_predictions[0] if future_predictions else None,
            'future_predictions': future_predictions
        }

    def make_enhanced_prediction(self, sentiment_data: Dict, technical_data: Dict, 
                               news_volume: int) -> Tuple[str, float, str]:
        """使用 FinBERT 情绪和技术指标來增强预测"""
        sentiment_score = sentiment_data.get('avg_sentiment', 0)
        sentiment_confidence = sentiment_data.get('avg_confidence', 0)
        sentiment_factor = sentiment_score * (0.5 + sentiment_confidence * 0.5)
        
        technical_factor = 0
        momentum_5d = technical_data.get('momentum_5d', 0)
        momentum_10d = technical_data.get('momentum_10d', 0)
        price_vs_sma20 = technical_data.get('price_vs_sma20', 0)
        volume_ratio = technical_data.get('volume_ratio', 1)
        
        technical_factor = (
            momentum_5d * 0.3 +
            momentum_10d * 0.2 +
            price_vs_sma20 * 0.3 +
            (volume_ratio - 1) * 0.2
        )
        
        news_factor = min(news_volume / 30.0, 1.0) * (1 if sentiment_score > 0 else -1)
        
        composite_score = (
            sentiment_factor * 0.40 +
            technical_factor * 0.45 +
            news_factor * 0.15
        )
        
        volatility = technical_data.get('volatility', 0.02)
        threshold = max(0.08, volatility * 2)
        
        if composite_score > threshold:
            prediction = "HIGHER"
            confidence = min(85, abs(composite_score) * 100 * 1.5)
        elif composite_score < -threshold:
            prediction = "LOWER"
            confidence = min(85, abs(composite_score) * 100 * 1.5)
        else:
            prediction = "SIDEWAYS"
            confidence = 50 - abs(composite_score) * 20
        
        factors = []
        if abs(sentiment_score) > 0.1:
            factors.append(f"FinBERT shows {'positive' if sentiment_score > 0 else 'negative'} sentiment")
        if abs(momentum_5d) > 0.02:
            factors.append(f"{'Strong upward' if momentum_5d > 0 else 'Downward'} 5-day momentum")
        if volume_ratio > 1.2:
            factors.append("Above-average trading volume")
        if abs(price_vs_sma20) > 0.02:
            factors.append(f"Price {'above' if price_vs_sma20 > 0 else 'below'} 20-day average")
        
        explanation = f"Analysis based on: {', '.join(factors) if factors else 'Mixed technical signals'}"
        
        return prediction, confidence, explanation
    
    def analyze_stock(self, symbol: str, progress_callback=None) -> Dict:
        """完成股票分析并更新进度"""
        if progress_callback:
            progress_callback("Starting analysis...", 10)
        
        # 導入新聞
        all_news = []
        
        if progress_callback:
            progress_callback("Fetching Yahoo Finance news...", 20)
        yahoo_news = self.get_free_news_yahoo(symbol)
        all_news.extend(yahoo_news)
        
        if progress_callback:
            progress_callback("Fetching MarketWatch news...", 30)
        mw_news = self.get_free_news_marketwatch(symbol)
        all_news.extend(mw_news)
        
        if progress_callback:
            progress_callback("Fetching general market news...", 40)
        general_news = self.get_general_market_news()
        all_news.extend(general_news[:30])

        # Keep more article coverage but remove duplicate headlines so repeated
        # RSS items do not overweight the same news in sentiment analysis.
        deduped_news = []
        seen_titles = set()
        for article in all_news:
            normalized_title = article.get('title', '').strip().lower()
            if not normalized_title or normalized_title in seen_titles:
                continue
            seen_titles.add(normalized_title)
            deduped_news.append(article)
        all_news = deduped_news
        
        # 分析情緒
        if progress_callback:
            progress_callback("Running FinBERT sentiment analysis...", 50)
        
        sentiment_results = []
        for i, article in enumerate(all_news):
            if progress_callback and i % 5 == 0:
                progress = 50 + (i / len(all_news)) * 30
                progress_callback(f"Analyzing article {i+1}/{len(all_news)}", progress)
            
            title = article.get('title', '')
            summary = article.get('summary', '')
            text = f"{title}. {summary}"
            
            if text.strip():
                score, label, confidence = self.analyze_finbert_sentiment(text)
                sentiment_results.append({
                    'score': score,
                    'label': label,
                    'confidence': confidence,
                    'article': article
                })
        
        # 計算指標
        if progress_callback:
            progress_callback("Calculating technical indicators...", 85)
        
        sentiment_data = {}
        if sentiment_results:
            scores = [r['score'] for r in sentiment_results]
            confidences = [r['confidence'] for r in sentiment_results]
            
            sentiment_data = {
                'avg_sentiment': np.mean(scores),
                'sentiment_std': np.std(scores),
                'avg_confidence': np.mean(confidences),
                'positive_ratio': len([s for s in scores if s > 0.1]) / len(scores),
                'negative_ratio': len([s for s in scores if s < -0.1]) / len(scores),
                'total_articles': len(sentiment_results)
            }
        else:
            sentiment_data = {
                'avg_sentiment': 0, 'sentiment_std': 0, 'avg_confidence': 0,
                'positive_ratio': 0, 'negative_ratio': 0, 'total_articles': 0
            }
        
        stock_data = self.get_stock_data_yfinance(symbol)
        technical_data = self.calculate_technical_indicators(stock_data)
        price_history = stock_data.get('history')
        daily_sentiment_series = self.build_daily_sentiment_series(
            price_history.index if price_history is not None and not price_history.empty else pd.Index([]),
            sentiment_results
        )

        # LSTM without sentiment and sentiment-aware LSTM for side-by-side comparison.
        lstm_prediction_data = self.lstm_predict_full(price_history)
        lstm_sentiment_prediction_data = self.lstm_predict_with_sentiment(
            price_history,
            daily_sentiment_series
        )
        
        prediction, confidence, explanation = self.make_enhanced_prediction(
            sentiment_data, technical_data, len(all_news)
        )
        
        if progress_callback:
            progress_callback("Analysis complete!", 100)
        
        results = {
            'symbol': symbol,
            'prediction': prediction,
            'confidence': f"{confidence:.1f}%",
            'explanation': explanation,
            'sentiment_analysis': {
                'avg_sentiment': f"{sentiment_data['avg_sentiment']:.3f}",
                'confidence': f"{sentiment_data['avg_confidence']:.3f}",
                'positive_ratio': f"{sentiment_data['positive_ratio']:.2%}",
                'negative_ratio': f"{sentiment_data['negative_ratio']:.2%}",
                'total_articles': sentiment_data['total_articles']
            },
            'technical_indicators': {
                'momentum_5d': f"{technical_data.get('momentum_5d', 0):.3f}",
                'momentum_10d': f"{technical_data.get('momentum_10d', 0):.3f}",
                'volume_ratio': f"{technical_data.get('volume_ratio', 1):.2f}",
                'volatility': f"{technical_data.get('volatility', 0):.4f}"
            },
            'current_price': stock_data.get('current_price', 'N/A'),
            'lstm_prediction': (
                lstm_prediction_data['next_prediction']
                if lstm_prediction_data else None
            ),
            'lstm_sentiment_prediction': (
                lstm_sentiment_prediction_data['next_prediction']
                if lstm_sentiment_prediction_data else None
            ),
            'lstm_predictions': (
                lstm_prediction_data['historical_predictions']
                if lstm_prediction_data else None
            ),
            'lstm_sentiment_predictions': (
                lstm_sentiment_prediction_data['historical_predictions']
                if lstm_sentiment_prediction_data else None
            ),
            'lstm_future_predictions': (
                lstm_prediction_data['future_predictions']
                if lstm_prediction_data else None
            ),
            'lstm_sentiment_future_predictions': (
                lstm_sentiment_prediction_data['future_predictions']
                if lstm_sentiment_prediction_data else None
            ),
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'articles_with_sentiment': sentiment_results,
            'all_articles': all_news,
            'price_history': price_history
        }
        
        return results


class FinBERTGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("FinBERT Stock Sentiment Analyzer")
        self.root.geometry("1200x800")
        self.root.configure(bg='#f0f0f0')
        
        self.analyzer = None
        self.current_results = None
        self.show_actual_var = tk.BooleanVar(value=True)
        self.show_combined_var = tk.BooleanVar(value=True)
        self.show_lstm_var = tk.BooleanVar(value=True)
        
        self.setup_gui()
        self.setup_analyzer()
    
    def setup_gui(self):
        """设置 GUI 组件"""
        # 主頁面
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # 配置網格權重
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(2, weight=1)
        
        # 標題
        title_label = ttk.Label(main_frame, text="FinBERT Stock Sentiment Analyzer", font=('Arial', 16, 'bold'))
        title_label.grid(row=0, column=0, columnspan=3, pady=(0, 20))
        
        # 輸入區
        input_frame = ttk.LabelFrame(main_frame, text="Stock Analysis", padding="10")
        input_frame.grid(row=1, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=(0, 10))
        input_frame.columnconfigure(1, weight=1)
        
        ttk.Label(input_frame, text="Stock Symbol:").grid(row=0, column=0, padx=(0, 10))
        
        self.symbol_var = tk.StringVar()
        symbol_entry = ttk.Entry(input_frame, textvariable=self.symbol_var, font=('Arial', 12))
        symbol_entry.grid(row=0, column=1, sticky=(tk.W, tk.E), padx=(0, 10))
        symbol_entry.bind('<Return>', lambda e: self.analyze_stock())
        
        self.analyze_btn = ttk.Button(input_frame, text="🔍 Analyze", command=self.analyze_stock)
        self.analyze_btn.grid(row=0, column=2)

        self.plot_btn = ttk.Button(
            input_frame,
            text="📈 Show Graph",
            command=self.plot_stock_graph
        )
        self.plot_btn.grid(row=0, column=3)
        ttk.Checkbutton(input_frame, text="Actual", variable=self.show_actual_var).grid(
            row=1, column=0, sticky=tk.W, pady=(10, 0)
        )
        ttk.Checkbutton(input_frame, text="LSTM + Sentiment", variable=self.show_combined_var).grid(
            row=1, column=1, sticky=tk.W, pady=(10, 0)
        )
        ttk.Checkbutton(input_frame, text="LSTM", variable=self.show_lstm_var).grid(
            row=1, column=2, sticky=tk.W, pady=(10, 0)
        )
        
        # 進度條
        self.progress_var = tk.StringVar(value="Ready")
        self.progress_label = ttk.Label(input_frame, textvariable=self.progress_var)
        self.progress_label.grid(row=2, column=0, columnspan=4, pady=(10, 0))
        
        self.progress_bar = ttk.Progressbar(input_frame, mode='determinate')
        self.progress_bar.grid(row=3, column=0, columnspan=4, sticky=(tk.W, tk.E), pady=(5, 0))
        
        # 頁面標簽
        self.notebook = ttk.Notebook(main_frame)
        self.notebook.grid(row=2, column=0, columnspan=3, sticky=(tk.W, tk.E, tk.N, tk.S), pady=(10, 0))
        
        # 反饋頁面
        self.results_frame = ttk.Frame(self.notebook)
        self.notebook.add(self.results_frame, text="📊 Analysis Results")
        
        # 文章頁面
        self.articles_frame = ttk.Frame(self.notebook)
        self.notebook.add(self.articles_frame, text="📰 News Articles")
        
        self.setup_results_tab()
        self.setup_articles_tab()
    
    def setup_results_tab(self):
        """设置结果显示的頁面"""
        self.results_frame.columnconfigure(0, weight=1)
        self.results_frame.rowconfigure(0, weight=1)
        
        # 文字區域
        self.results_text = scrolledtext.ScrolledText(
            self.results_frame, 
            wrap=tk.WORD, 
            font=('Courier', 10),
            bg='white'
        )
        self.results_text.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), padx=5, pady=5)
        
        # 進度條
        self.results_text.insert(tk.END, "Enter a stock symbol and click 'Analyze' to begin...\n\n")
        self.results_text.insert(tk.END, "📝 Features:\n")
        self.results_text.insert(tk.END, "• FinBERT sentiment analysis of news articles\n")
        self.results_text.insert(tk.END, "• Technical indicators and momentum analysis\n")
        self.results_text.insert(tk.END, "• Price prediction with confidence scores\n")
        self.results_text.insert(tk.END, "• Clickable news article links\n")
        self.results_text.config(state=tk.DISABLED)
    
    def setup_articles_tab(self):
        """设置文章显示的頁面"""
        self.articles_frame.columnconfigure(0, weight=1)
        self.articles_frame.rowconfigure(0, weight=1)
        
        # 表格第一行
        columns = ('Title', 'Source', 'Sentiment', 'Confidence', 'Link')
        self.articles_tree = ttk.Treeview(self.articles_frame, columns=columns, show='headings', height=20)
        
        # 一行大小
        self.articles_tree.heading('Title', text='Article Title')
        self.articles_tree.heading('Source', text='Source')
        self.articles_tree.heading('Sentiment', text='Sentiment')
        self.articles_tree.heading('Confidence', text='Confidence')
        self.articles_tree.heading('Link', text='Link')
        
        self.articles_tree.column('Title', width=400)
        self.articles_tree.column('Source', width=100)
        self.articles_tree.column('Sentiment', width=80)
        self.articles_tree.column('Confidence', width=80)
        self.articles_tree.column('Link', width=60)
        
        # scrollbar
        scrollbar_articles = ttk.Scrollbar(self.articles_frame, orient=tk.VERTICAL, command=self.articles_tree.yview)
        self.articles_tree.configure(yscrollcommand=scrollbar_articles.set)
        self.articles_tree.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), padx=(5, 0), pady=5)
        scrollbar_articles.grid(row=0, column=1, sticky=(tk.N, tk.S), pady=5)
        
        # 雙擊開啓
        self.articles_tree.bind('<Double-1>', self.open_article_link)
        
        # 内容菜單
        self.setup_context_menu()
    
    def setup_context_menu(self):
        """右鍵功能"""
        self.context_menu = tk.Menu(self.root, tearoff=0)
        self.context_menu.add_command(label="Open Link", command=self.open_selected_link)
        self.context_menu.add_command(label="Copy Title", command=self.copy_title)
        self.context_menu.add_command(label="Copy Link", command=self.copy_link)
        
        self.articles_tree.bind('<Button-3>', self.show_context_menu)  # 右鍵
    
    def show_context_menu(self, event):
        """右鍵顯示"""
        try:
            item = self.articles_tree.identify_row(event.y)
            if item:
                self.articles_tree.selection_set(item)
                self.context_menu.post(event.x_root, event.y_root)
        except:
            pass
    
    def open_selected_link(self):
        """指向開啓文章"""
        self.open_article_link(None)
    
    def copy_title(self):
        """複製標題"""
        selection = self.articles_tree.selection()
        if selection and self.current_results:
            item = self.articles_tree.item(selection[0])
            title = item['values'][0]
            self.root.clipboard_clear()
            self.root.clipboard_append(title)
    
    def copy_link(self):
        """複製鏈接"""
        selection = self.articles_tree.selection()
        if selection and self.current_results:
            item_id = selection[0]
            # 找文章
            for article_data in self.current_results.get('articles_with_sentiment', []):
                article = article_data['article']
                if article['title'] in item_id:
                    self.root.clipboard_clear()
                    self.root.clipboard_append(article.get('link', ''))
                    break
    
    def open_article_link(self, event):
        """開啓文章"""
        selection = self.articles_tree.selection()
        if selection and self.current_results:
            item_values = self.articles_tree.item(selection[0])['values']
            title = item_values[0]
            
            # 找題目對的文章
            for article_data in self.current_results.get('articles_with_sentiment', []):
                article = article_data['article']
                if article['title'] == title:
                    link = article.get('link', '')
                    if link:
                        webbrowser.open(link)
                    break
    
    def setup_analyzer(self):
        """在单独的线程中初始化分析器 FinBERT"""
        def init_analyzer():
            try:
                self.progress_var.set("Loading FinBERT model...")
                self.progress_bar['value'] = 50
                self.analyzer = FinBERTStockAnalyzer()
                self.progress_var.set("Ready")
                self.progress_bar['value'] = 0
                self.analyze_btn.config(state='normal')
            except Exception as e:
                messagebox.showerror("Error", f"Failed to load FinBERT model: {e}")
                self.progress_var.set("Error loading model")
        
        self.analyze_btn.config(state='disabled')
        thread = threading.Thread(target=init_analyzer, daemon=True)
        thread.start()
    
    def update_progress(self, message, value):
        """進度條更新"""
        self.progress_var.set(message)
        self.progress_bar['value'] = value
        self.root.update_idletasks()
    
    def analyze_stock(self):
        """在单独的线程中分析库存"""
        symbol = self.symbol_var.get().strip().upper()
        if not symbol:
            messagebox.showwarning("Warning", "Please enter a stock symbol")
            return
        
        if not self.analyzer:
            messagebox.showwarning("Warning", "Analyzer not ready. Please wait.")
            return
        
        def run_analysis():
            try:
                self.analyze_btn.config(state='disabled')
                results = self.analyzer.analyze_stock(symbol, self.update_progress)
                
                # Update GUI
                self.root.after(0, lambda: self.display_results(results))
                
            except Exception as e:
                self.root.after(0, lambda: messagebox.showerror("Error", f"Analysis failed: {e}"))
            finally:
                self.root.after(0, lambda: self.analyze_btn.config(state='normal'))
                self.root.after(0, lambda: self.update_progress("Ready", 0))
        
        thread = threading.Thread(target=run_analysis, daemon=True)
        thread.start()
    
    def display_results(self, results):
        """展示結果"""
        self.current_results = results
        current_price = results.get('current_price')
        current_price_text = f"${current_price:.2f}" if isinstance(current_price, (int, float, np.integer, np.floating)) else "N/A"
        lstm_sentiment_prediction = results.get('lstm_sentiment_prediction')
        lstm_sentiment_prediction_text = (
            f"${lstm_sentiment_prediction:.2f}"
            if isinstance(lstm_sentiment_prediction, (int, float, np.integer, np.floating))
            else "N/A"
        )
        
        # 更新反饋頁面/答案頁面
        self.results_text.config(state=tk.NORMAL)
        self.results_text.delete(1.0, tk.END)
        
        # 數據顯示format
        output = "=" * 70 + "\n"
        output += f"🎯 FINBERT STOCK ANALYSIS: {results['symbol']}\n"
        output += "=" * 70 + "\n\n"
        
        output += f"🎯 Prediction: {results['prediction']}\n"
        output += f"🎲 Confidence: {results['confidence']}\n"
        output += f"💰 Current Price: {current_price_text}\n\n"
        output += f"📉 LSTM + Sentiment Predicted Price (Next Day): {lstm_sentiment_prediction_text}\n\n"
        
        output += "🤖 FinBERT Sentiment Analysis:\n"
        sent = results['sentiment_analysis']
        output += f"   Average Sentiment: {sent['avg_sentiment']}\n"
        output += f"   Model Confidence: {sent['confidence']}\n"
        output += f"   Positive Articles: {sent['positive_ratio']}\n"
        output += f"   Negative Articles: {sent['negative_ratio']}\n"
        output += f"   Total Articles: {sent['total_articles']}\n\n"
        
        output += "📈 Technical Indicators:\n"
        tech = results['technical_indicators']
        output += f"   5-Day Momentum: {tech['momentum_5d']}\n"
        output += f"   10-Day Momentum: {tech['momentum_10d']}\n"
        output += f"   Volume Ratio: {tech['volume_ratio']}\n"
        output += f"   Volatility: {tech['volatility']}\n\n"
        
        output += f"💡 {results['explanation']}\n"
        output += f"⏰ Analysis Time: {results['timestamp']}\n"
        output += "=" * 70 + "\n\n"
        
        output += "📰 Switch to 'News Articles' tab to see all articles with sentiment scores and clickable links!\n"
        
        self.results_text.insert(tk.END, output)
        self.results_text.config(state=tk.DISABLED)
        
        self.update_articles_display(results)
        
        self.notebook.select(0)
    
    def update_articles_display(self, results):
        """更新文章表格"""
        # 刪除
        for item in self.articles_tree.get_children():
            self.articles_tree.delete(item)
        
        # 文章加情緒
        for article_data in results.get('articles_with_sentiment', []):
            article = article_data['article']
            score = article_data['score']
            label = article_data['label']
            confidence = article_data['confidence']
            
            # 情緒顯示format
            sentiment_text = f"{label.title()} ({score:.3f})"
            confidence_text = f"{confidence:.3f}"
            
            # 如果標題太長
            title = article['title']
            if len(title) > 80:
                title = title[:77] + "..."
            
            # 情緒顔色
            if score > 0.1:
                tags = ('positive',)
            elif score < -0.1:
                tags = ('negative',)
            else:
                tags = ('neutral',)
            
            self.articles_tree.insert('', tk.END, values=(
                title,
                article['source'],
                sentiment_text,
                confidence_text,
                "🔗 Open"
            ), tags=tags)
        
        # 染色
        self.articles_tree.tag_configure('positive', background='#e6ffe6')
        self.articles_tree.tag_configure('negative', background='#ffe6e6')
        self.articles_tree.tag_configure('neutral', background='#f0f0f0')

    def plot_stock_graph(self):
        if not self.current_results:
            messagebox.showwarning("Warning", "No data to plot")
            return

        if not any([
            self.show_actual_var.get(),
            self.show_combined_var.get(),
            self.show_lstm_var.get()
        ]):
            messagebox.showwarning("Warning", "Please select at least one line to show")
            return

        df = self.current_results.get('price_history')
        if df is None or df.empty:
            messagebox.showwarning("Warning", "No price history")
            return

        import matplotlib.pyplot as plt

        plt.figure(figsize=(10,5))

        cutoff_date = df.index[-1] - pd.DateOffset(months=6)
        visible_df = df[df.index >= cutoff_date].copy()
        if visible_df.empty:
            visible_df = df.copy()

        visible_index = visible_df.index
        # Actual price
        if self.show_actual_var.get():
            plt.plot(visible_index, visible_df['Close'], label="Actual Price")

        lstm_preds = self.current_results.get('lstm_predictions')
        lstm_sentiment_preds = self.current_results.get('lstm_sentiment_predictions')
        lstm_future_predictions = self.current_results.get('lstm_future_predictions') or []
        lstm_sentiment_future_predictions = self.current_results.get('lstm_sentiment_future_predictions') or []

        if lstm_sentiment_preds and self.show_combined_var.get():
            combined_series = pd.Series(lstm_sentiment_preds, index=df.index, dtype=float)
            combined_series = combined_series.reindex(visible_index)
            future_dates = [
                df.index[-1] + pd.tseries.offsets.BDay(i)
                for i in range(1, len(lstm_sentiment_future_predictions) + 1)
            ]
            combined_plot = pd.concat([
                combined_series,
                pd.Series(lstm_sentiment_future_predictions, index=future_dates, dtype=float)
            ])
            plt.plot(
                combined_plot.index,
                combined_plot.values,
                color='green',
                linewidth=1.5,
                label="LSTM + Sentiment"
            )

        if lstm_preds and self.show_lstm_var.get():
            lstm_series = pd.Series(lstm_preds, index=df.index, dtype=float)
            lstm_series = lstm_series.reindex(visible_index)
            future_dates = [
                df.index[-1] + pd.tseries.offsets.BDay(i)
                for i in range(1, len(lstm_future_predictions) + 1)
            ]
            lstm_plot = pd.concat([
                lstm_series,
                pd.Series(lstm_future_predictions, index=future_dates, dtype=float)
            ])
            plt.plot(
                lstm_plot.index,
                lstm_plot.values,
                color='red',
                linewidth=1.5,
                label="LSTM Prediction Only"
            )

        plt.title("Stock Price vs LSTM Prediction")
        plt.xlabel("Date")
        plt.ylabel("Price")
        plt.legend()
        plt.grid(True)

        plt.show()


def main():
    # 檢查import
    required_packages = [
        "transformers", "torch", "yfinance", "feedparser", 
        "beautifulsoup4", "pandas", "numpy", "requests"
    ]
    
    print("🚀 FinBERT Stock Sentiment Analyzer GUI")
    print("📦 Required packages:")
    print("pip install " + " ".join(required_packages))
    print("\n⚠️  First run will download FinBERT model (~500MB)")
    print("🔥 GPU recommended for faster processing")
    print("🖥️  Starting GUI...")
    
    root = tk.Tk()
    app = FinBERTGUI(root)
    
    # 放中央
    root.update_idletasks()
    x = (root.winfo_screenwidth() // 2) - (1200 // 2)
    y = (root.winfo_screenheight() // 2) - (800 // 2)
    root.geometry(f"1200x800+{x}+{y}")
    
    # 視窗效果 
    try:
        root.iconname("FinBERT Analyzer")
    except:
        pass
    
    # 關掉
    def on_closing():
        if messagebox.askokcancel("Quit", "Do you want to quit?"):
            root.destroy()
    
    root.protocol("WM_DELETE_WINDOW", on_closing)
    
    # 開始GUI
    root.mainloop()


if __name__ == "__main__":
    main()
