from flask import Flask, render_template, request, redirect, url_for, flash, Response
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from werkzeug.security import generate_password_hash, check_password_hash

import requests
import yfinance as yf
import numpy as np
import plotly.graph_objs as go
import json
import os
import csv
import io
import xml.etree.ElementTree as ET
from urllib.parse import quote_plus

from tensorflow.keras.models import load_model
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import MinMaxScaler
from statsmodels.tsa.arima.model import ARIMA
from datetime import datetime

app = Flask(__name__)
app.config["SECRET_KEY"] = "your_secret_key_here"
app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///stock_users.db"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
app.config["NEWS_API_KEY"] = "PASTE_YOUR_NEWSAPI_KEY_HERE"

db = SQLAlchemy(app)

login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = "login"

CUSTOM_SCREENER_FILE = "custom_screeners.json"
PORTFOLIO_FILE = "portfolio.json"
ALERTS_FILE = "alerts.json"

POPULAR_SCREENER_SYMBOLS = [
    "RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS", "ICICIBANK.NS",
    "TATAMOTORS.NS", "SBIN.NS", "ITC.NS", "LT.NS", "WIPRO.NS",
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "TSLA"
]

HOME_MARKET_SYMBOLS = [
    "RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS", "ICICIBANK.NS",
    "TATAMOTORS.NS", "SBIN.NS", "ITC.NS", "LT.NS", "WIPRO.NS",
    "AAPL", "MSFT", "GOOGL", "NVDA", "TSLA"
]

try:
    model = load_model("stock_dl_model.h5")
except Exception:
    model = None


# -------------------- DATABASE MODELS --------------------

class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(100), nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(255), nullable=False)


class Prediction(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    stock_symbol = db.Column(db.String(20), nullable=False)
    open_price = db.Column(db.Float)
    high_price = db.Column(db.Float)
    low_price = db.Column(db.Float)
    close_price = db.Column(db.Float)
    lr_pred = db.Column(db.Float)
    arima_pred = db.Column(db.Float)
    dl_pred = db.Column(db.Float)
    avg_pred = db.Column(db.Float)
    signal = db.Column(db.String(20))
    confidence = db.Column(db.String(20))
    agreement_score = db.Column(db.Float)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False)


class Watchlist(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    stock_symbol = db.Column(db.String(20), nullable=False)
    added_at = db.Column(db.DateTime, default=datetime.utcnow)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False)


@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))


# -------------------- GENERIC JSON STORAGE --------------------

def load_json_file(path):
    if not os.path.exists(path):
        return []
    try:
        with open(path, "r") as f:
            return json.load(f)
    except Exception:
        return []


def save_json_file(path, data):
    with open(path, "w") as f:
        json.dump(data, f, indent=4)


# -------------------- CUSTOM SCREENER STORAGE --------------------

def load_custom_screeners():
    return load_json_file(CUSTOM_SCREENER_FILE)


def save_custom_screeners(screeners):
    save_json_file(CUSTOM_SCREENER_FILE, screeners)


def get_user_custom_screeners(user_id):
    return [s for s in load_custom_screeners() if s.get("user_id") == user_id]


def add_custom_screener(user_id, name, min_price, max_price, min_volume, trend, above_ma20, min_change):
    all_screeners = load_custom_screeners()

    new_item = {
        "id": int(datetime.utcnow().timestamp() * 1000),
        "user_id": user_id,
        "name": name,
        "min_price": min_price,
        "max_price": max_price,
        "min_volume": min_volume,
        "trend": trend,
        "above_ma20": above_ma20,
        "min_change": min_change,
        "created_at": datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
    }

    all_screeners.append(new_item)
    save_custom_screeners(all_screeners)


def delete_custom_screener_by_id(screener_id, user_id):
    updated = [
        s for s in load_custom_screeners()
        if not (s.get("id") == screener_id and s.get("user_id") == user_id)
    ]
    save_custom_screeners(updated)


def find_custom_screener(screener_id, user_id):
    for s in load_custom_screeners():
        if s.get("id") == screener_id and s.get("user_id") == user_id:
            return s
    return None


# -------------------- PORTFOLIO STORAGE --------------------

def load_portfolio_items():
    return load_json_file(PORTFOLIO_FILE)


def save_portfolio_items(items):
    save_json_file(PORTFOLIO_FILE, items)


def get_user_portfolio(user_id):
    return [p for p in load_portfolio_items() if p.get("user_id") == user_id]


def add_portfolio_item(user_id, symbol, quantity, buy_price):
    items = load_portfolio_items()
    items.append({
        "id": int(datetime.utcnow().timestamp() * 1000),
        "user_id": user_id,
        "symbol": symbol.upper(),
        "quantity": quantity,
        "buy_price": buy_price,
        "created_at": datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
    })
    save_portfolio_items(items)


def delete_portfolio_item_by_id(item_id, user_id):
    items = load_portfolio_items()
    updated = [p for p in items if not (p.get("id") == item_id and p.get("user_id") == user_id)]
    save_portfolio_items(updated)


# -------------------- ALERT STORAGE --------------------

def load_alerts():
    return load_json_file(ALERTS_FILE)


def save_alerts(alerts):
    save_json_file(ALERTS_FILE, alerts)


def get_user_alerts(user_id):
    return [a for a in load_alerts() if a.get("user_id") == user_id]


def add_alert(user_id, symbol, condition, target_price):
    alerts = load_alerts()
    alerts.append({
        "id": int(datetime.utcnow().timestamp() * 1000),
        "user_id": user_id,
        "symbol": symbol.upper(),
        "condition": condition,
        "target_price": target_price,
        "created_at": datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
    })
    save_alerts(alerts)


def delete_alert_by_id(alert_id, user_id):
    alerts = load_alerts()
    updated = [a for a in alerts if not (a.get("id") == alert_id and a.get("user_id") == user_id)]
    save_alerts(updated)


# -------------------- HELPER FUNCTIONS --------------------

def safe_dl_prediction(prices):
    try:
        if model is None or len(prices) < 4:
            return None

        scaler = MinMaxScaler(feature_range=(0, 1))
        scaled_prices = scaler.fit_transform(prices.reshape(-1, 1))

        last4_scaled = scaled_prices[-4:].reshape(1, 4, 1)
        pred_scaled = model.predict(last4_scaled, verbose=0)

        dl_pred = float(scaler.inverse_transform(pred_scaled)[0][0])
        current_close = float(prices[-1])

        if current_close > 0:
            diff_ratio = abs(dl_pred - current_close) / current_close
            if diff_ratio > 0.25:
                return None

        return dl_pred
    except Exception:
        return None


def calculate_confidence(close_price, predictions):
    if not predictions:
        return "Low", 0.0

    if len(predictions) == 1:
        return "Low", 33.0

    spread = max(predictions) - min(predictions)
    spread_percent = (spread / close_price) * 100 if close_price else 100

    if spread_percent <= 1.5:
        return "High", round(100 - min(spread_percent * 15, 100), 2)
    elif spread_percent <= 4:
        return "Medium", round(75 - min((spread_percent - 1.5) * 10, 40), 2)
    else:
        return "Low", round(max(20, 60 - spread_percent * 5), 2)


def build_signal(close_price, lr_pred, arima_pred, dl_pred):
    usable = []

    if lr_pred is not None:
        usable.append(lr_pred)
    if arima_pred is not None:
        usable.append(arima_pred)
    if dl_pred is not None:
        usable.append(dl_pred)

    if not usable:
        return None, None, None, None, "Low", 0.0

    avg_pred = sum(usable) / len(usable)
    expected_move = avg_pred - close_price
    expected_move_percent = (expected_move / close_price) * 100 if close_price != 0 else 0

    if avg_pred > close_price * 1.01:
        signal = "BUY"
    elif avg_pred < close_price * 0.99:
        signal = "SELL"
    else:
        signal = "HOLD"

    confidence, agreement_score = calculate_confidence(close_price, usable)
    return avg_pred, expected_move, expected_move_percent, signal, confidence, agreement_score


def calculate_rsi(close_series, period=14):
    delta = close_series.diff()
    gain = delta.where(delta > 0, 0).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def calculate_macd(close_series):
    ema12 = close_series.ewm(span=12, adjust=False).mean()
    ema26 = close_series.ewm(span=26, adjust=False).mean()

    macd_line = ema12 - ema26
    signal_line = macd_line.ewm(span=9, adjust=False).mean()
    histogram = macd_line - signal_line

    return macd_line, signal_line, histogram


def calculate_bollinger_bands(close_series, period=20):
    ma = close_series.rolling(window=period).mean()
    std = close_series.rolling(window=period).std()
    upper_band = ma + (2 * std)
    lower_band = ma - (2 * std)
    return upper_band, lower_band


def build_prediction_explanation(close_price, avg_pred, signal, confidence, agreement_score, ma20, rsi, macd, macd_signal):
    reasons = []

    if avg_pred is not None:
        if avg_pred > close_price:
            reasons.append("Average predicted price is above the current close price.")
        elif avg_pred < close_price:
            reasons.append("Average predicted price is below the current close price.")
        else:
            reasons.append("Average predicted price is very close to the current close price.")

    if ma20 is not None:
        if close_price > ma20:
            reasons.append("Current price is above the 20-day moving average, which suggests positive short-term momentum.")
        else:
            reasons.append("Current price is below the 20-day moving average, which suggests weaker short-term momentum.")

    if rsi is not None:
        if rsi > 70:
            reasons.append("RSI is above 70, which may indicate overbought conditions.")
        elif rsi < 30:
            reasons.append("RSI is below 30, which may indicate oversold conditions.")
        else:
            reasons.append("RSI is in a normal range, which suggests balanced momentum.")

    if macd is not None and macd_signal is not None:
        if macd > macd_signal:
            reasons.append("MACD is above the signal line, which supports bullish momentum.")
        else:
            reasons.append("MACD is below the signal line, which supports bearish momentum.")

    reasons.append(f"Overall model confidence is {confidence} with agreement score of {agreement_score}%.")

    if signal == "BUY":
        summary = "The stock shows a positive outlook based on the combined prediction models and technical indicators."
    elif signal == "SELL":
        summary = "The stock shows a weaker outlook based on the combined prediction models and technical indicators."
    else:
        summary = "The stock shows a mixed or stable outlook, so holding is the safer signal for now."

    return summary, reasons


def get_google_news_rss(query="stock market", page_size=12):
    try:
        q = quote_plus(query)
        url = f"https://news.google.com/rss/search?q={q}&hl=en-IN&gl=IN&ceid=IN:en"

        response = requests.get(url, timeout=10, headers={"User-Agent": "Mozilla/5.0"})
        response.raise_for_status()

        root = ET.fromstring(response.content)
        items = root.findall(".//item")

        articles = []
        for item in items[:page_size]:
            title = item.findtext("title")
            link = item.findtext("link")
            pub_date = item.findtext("pubDate")
            source = item.findtext("source")

            if not title or not link:
                continue

            articles.append({
                "title": title,
                "url": link,
                "image": None,
                "description": "Live news article from Google News.",
                "published_at": pub_date if pub_date else "Latest",
                "source": source if source else "Google News"
            })

        return articles
    except Exception:
        return []


def get_live_news(query="stock market", category="business", language="en", page_size=12):
    api_key = app.config.get("NEWS_API_KEY")

    if api_key and api_key != "PASTE_YOUR_NEWSAPI_KEY_HERE":
        url = "https://newsapi.org/v2/top-headlines"
        params = {
            "apiKey": api_key,
            "category": category,
            "q": query,
            "language": language,
            "pageSize": page_size
        }

        try:
            response = requests.get(url, params=params, timeout=10)
            data = response.json()

            articles = data.get("articles", [])
            cleaned_articles = []

            for article in articles:
                title = article.get("title")
                article_url = article.get("url")
                image = article.get("urlToImage")
                description = article.get("description")
                published_at = article.get("publishedAt")
                source_name = article.get("source", {}).get("name", "Unknown Source")

                if not title or not article_url:
                    continue

                if published_at:
                    try:
                        dt = datetime.fromisoformat(published_at.replace("Z", "+00:00"))
                        published_at = dt.strftime("%d %b %Y, %I:%M %p")
                    except Exception:
                        pass

                cleaned_articles.append({
                    "title": title,
                    "url": article_url,
                    "image": image,
                    "description": description,
                    "published_at": published_at,
                    "source": source_name
                })

            if cleaned_articles:
                return cleaned_articles
        except Exception:
            pass

    return get_google_news_rss(query=query, page_size=page_size)


def is_in_watchlist(symbol, user_id):
    item = Watchlist.query.filter_by(stock_symbol=symbol, user_id=user_id).first()
    return item is not None


def fetch_screener_metrics(symbol):
    try:
        data = yf.download(
            symbol,
            period="3mo",
            auto_adjust=False,
            progress=False,
            multi_level_index=False
        )

        if data.empty:
            return None

        data = data.dropna(subset=["Open", "High", "Low", "Close", "Volume"])
        if len(data) < 25:
            return None

        data["MA20"] = data["Close"].rolling(window=20).mean()
        data["AVG_VOL20"] = data["Volume"].rolling(window=20).mean()

        latest = data.iloc[-1]
        previous = data.iloc[-2]

        close_price = float(latest["Close"])
        ma20 = float(latest["MA20"]) if not np.isnan(latest["MA20"]) else None
        volume = float(latest["Volume"])
        avg_vol20 = float(latest["AVG_VOL20"]) if not np.isnan(latest["AVG_VOL20"]) else None
        pct_change = ((close_price - float(previous["Close"])) / float(previous["Close"])) * 100

        if ma20 is None or avg_vol20 is None:
            return None

        if close_price > ma20 * 1.01:
            trend = "Bullish"
        elif close_price < ma20 * 0.99:
            trend = "Bearish"
        else:
            trend = "Neutral"

        return {
            "symbol": symbol,
            "close_price": round(close_price, 2),
            "ma20": round(ma20, 2),
            "volume": int(volume),
            "avg_vol20": int(avg_vol20),
            "pct_change": round(pct_change, 2),
            "trend": trend,
            "above_ma20": close_price > ma20,
            "high_volume": volume > avg_vol20 * 1.5,
            "breakout": close_price > ma20 and pct_change > 1
        }
    except Exception:
        return None


def get_built_in_screener_results(screener_type):
    results = []

    for symbol in POPULAR_SCREENER_SYMBOLS:
        item = fetch_screener_metrics(symbol)
        if item:
            results.append(item)

    if screener_type == "bullish":
        results = [r for r in results if r["trend"] == "Bullish"]
    elif screener_type == "bearish":
        results = [r for r in results if r["trend"] == "Bearish"]
    elif screener_type == "breakout":
        results = [r for r in results if r["breakout"]]
    elif screener_type == "high_volume":
        results = [r for r in results if r["high_volume"]]
    elif screener_type == "above_ma20":
        results = [r for r in results if r["above_ma20"]]

    return results


def run_custom_screener_rules(screener):
    results = []

    for symbol in POPULAR_SCREENER_SYMBOLS:
        item = fetch_screener_metrics(symbol)
        if not item:
            continue

        if screener["min_price"] is not None and item["close_price"] < screener["min_price"]:
            continue
        if screener["max_price"] is not None and item["close_price"] > screener["max_price"]:
            continue
        if screener["min_volume"] is not None and item["volume"] < screener["min_volume"]:
            continue
        if screener["trend"] != "Any" and item["trend"] != screener["trend"]:
            continue
        if screener["above_ma20"] and not item["above_ma20"]:
            continue
        if screener["min_change"] is not None and item["pct_change"] < screener["min_change"]:
            continue

        results.append(item)

    return results


def fetch_latest_snapshot(symbol):
    try:
        data = yf.download(
            symbol,
            period="5d",
            auto_adjust=False,
            progress=False,
            multi_level_index=False
        )

        if data.empty or len(data) < 2:
            return None

        data = data.dropna(subset=["Close", "Volume"])
        latest = data.iloc[-1]
        previous = data.iloc[-2]

        close_price = float(latest["Close"])
        prev_close = float(previous["Close"])
        pct_change = ((close_price - prev_close) / prev_close) * 100 if prev_close != 0 else 0
        volume = float(latest["Volume"])

        return {
            "symbol": symbol,
            "close_price": round(close_price, 2),
            "pct_change": round(pct_change, 2),
            "volume": int(volume)
        }
    except Exception:
        return None


def get_market_movers():
    snapshots = []

    for symbol in HOME_MARKET_SYMBOLS:
        item = fetch_latest_snapshot(symbol)
        if item:
            snapshots.append(item)

    top_gainers = sorted(snapshots, key=lambda x: x["pct_change"], reverse=True)[:5]
    top_losers = sorted(snapshots, key=lambda x: x["pct_change"])[:5]
    most_active = sorted(snapshots, key=lambda x: x["volume"], reverse=True)[:5]

    return top_gainers, top_losers, most_active


def build_compare_data(symbol):
    symbol = symbol.upper()
    data = yf.download(symbol, period="6mo", auto_adjust=False, progress=False, multi_level_index=False)

    if data.empty:
        return None

    data = data.dropna(subset=["Open", "High", "Low", "Close", "Volume"])
    if len(data) < 30:
        return None

    data["MA20"] = data["Close"].rolling(window=20).mean()
    data["RSI"] = calculate_rsi(data["Close"])

    latest = data.iloc[-1]
    previous = data.iloc[-2]

    prices = data["Close"].astype(float).to_numpy()

    X = np.arange(len(prices)).reshape(-1, 1)
    lr_model = LinearRegression()
    lr_model.fit(X, prices)
    lr_pred = float(lr_model.predict([[len(prices)]])[0])

    try:
        arima_model = ARIMA(prices, order=(5, 1, 0))
        arima_fit = arima_model.fit()
        arima_pred = float(arima_fit.forecast(steps=1)[0])
    except Exception:
        arima_pred = None

    dl_pred = safe_dl_prediction(prices)

    close_price = float(latest["Close"])
    avg_pred, _, _, signal, confidence, agreement_score = build_signal(close_price, lr_pred, arima_pred, dl_pred)

    pct_change = ((close_price - float(previous["Close"])) / float(previous["Close"])) * 100 if float(previous["Close"]) != 0 else 0
    rsi_value = float(latest["RSI"]) if not np.isnan(latest["RSI"]) else None

    return {
        "symbol": symbol,
        "close_price": round(close_price, 2),
        "avg_pred": round(avg_pred, 2) if avg_pred is not None else None,
        "signal": signal,
        "confidence": confidence,
        "agreement_score": round(agreement_score, 2),
        "rsi": round(rsi_value, 2) if rsi_value is not None else None,
        "pct_change": round(pct_change, 2)
    }


def evaluate_alert_status(alert):
    snapshot = fetch_latest_snapshot(alert["symbol"])
    if not snapshot:
        return {**alert, "current_price": None, "triggered": False}

    current_price = snapshot["close_price"]
    triggered = False

    if alert["condition"] == "above" and current_price > alert["target_price"]:
        triggered = True
    if alert["condition"] == "below" and current_price < alert["target_price"]:
        triggered = True

    return {
        **alert,
        "current_price": current_price,
        "triggered": triggered
    }


# -------------------- HOME --------------------

@app.route("/")
def home():
    market_cards = [
        {"name": "NIFTY 50", "value": "24,050.60", "change": "+275.50 (+1.16%)"},
        {"name": "BANK NIFTY", "value": "55,912.75", "change": "+1,091.05 (+1.99%)"},
        {"name": "FIN NIFTY", "value": "26,213.90", "change": "+528.05 (+2.06%)"},
        {"name": "SENSEX", "value": "77,550.25", "change": "+918.60 (+1.20%)"},
        {"name": "MIDCPNIFTY", "value": "13,406.35", "change": "+199.05 (+1.51%)"},
    ]

    live_scanner_cards = [
        {"title": "Bullish Signal", "stocks": [("Reliance", "2945.20", "+1.42%"), ("Tata Motors", "1045.80", "+2.10%")]},
        {"title": "Bearish Signal", "stocks": [("Infosys", "1452.35", "-0.85%"), ("Wipro", "489.20", "-1.05%")]},
        {"title": "High Volume", "stocks": [("HDFC Bank", "1688.25", "+0.74%"), ("ICICI Bank", "1210.90", "+1.12%")]},
        {"title": "Top Movers", "stocks": [("Adani Ports", "1324.50", "+2.44%"), ("SBI", "812.30", "+1.91%")]},
    ]

    trending_cards = [
        "Intraday Crossover",
        "Supertrend Stocks",
        "Breakout Stocks",
        "Open High Stocks",
        "Dividend Stocks",
        "Large Cap Stocks"
    ]

    top_gainers, top_losers, most_active = get_market_movers()

    return render_template(
        "home.html",
        market_cards=market_cards,
        live_scanner_cards=live_scanner_cards,
        trending_cards=trending_cards,
        top_gainers=top_gainers,
        top_losers=top_losers,
        most_active=most_active
    )


# -------------------- AUTH --------------------

@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "POST":
        username = request.form["username"].strip()
        email = request.form["email"].strip()
        password = request.form["password"]

        existing_user = User.query.filter_by(email=email).first()
        if existing_user:
            flash("Email already registered. Please login.")
            return redirect(url_for("signup"))

        hashed_password = generate_password_hash(password)
        new_user = User(username=username, email=email, password_hash=hashed_password)

        db.session.add(new_user)
        db.session.commit()

        flash("Account created successfully. Please login.")
        return redirect(url_for("login"))

    return render_template("signup.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form["email"].strip()
        password = request.form["password"]

        user = User.query.filter_by(email=email).first()

        if user and check_password_hash(user.password_hash, password):
            login_user(user)
            flash("Login successful.")
            return redirect(url_for("dashboard"))
        else:
            flash("Invalid email or password.")

    return render_template("login.html")


@app.route("/logout")
@login_required
def logout():
    logout_user()
    flash("Logged out successfully.")
    return redirect(url_for("home"))


# -------------------- NEWS --------------------

@app.route("/news")
def news():
    query = request.args.get("q", "stock market")
    articles = get_live_news(query=query, category="business", language="en", page_size=18)
    return render_template("news.html", articles=articles, query=query)


# -------------------- CREATE --------------------

@app.route("/create", methods=["GET", "POST"])
@login_required
def create():
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        min_price_raw = request.form.get("min_price", "").strip()
        max_price_raw = request.form.get("max_price", "").strip()
        min_volume_raw = request.form.get("min_volume", "").strip()
        trend = request.form.get("trend", "Any").strip()
        above_ma20 = True if request.form.get("above_ma20") == "yes" else False
        min_change_raw = request.form.get("min_change", "").strip()

        if not name:
            flash("Please enter a screener name.")
            return redirect(url_for("create"))

        def parse_float(value):
            try:
                return float(value) if value else None
            except Exception:
                return None

        def parse_int(value):
            try:
                return int(value) if value else None
            except Exception:
                return None

        min_price = parse_float(min_price_raw)
        max_price = parse_float(max_price_raw)
        min_volume = parse_int(min_volume_raw)
        min_change = parse_float(min_change_raw)

        add_custom_screener(
            user_id=current_user.id,
            name=name,
            min_price=min_price,
            max_price=max_price,
            min_volume=min_volume,
            trend=trend,
            above_ma20=above_ma20,
            min_change=min_change
        )

        flash("Custom screener saved successfully.")
        return redirect(url_for("create"))

    saved_screeners = get_user_custom_screeners(current_user.id)
    return render_template("create.html", saved_screeners=saved_screeners)


@app.route("/create/delete/<int:screener_id>")
@login_required
def delete_custom_screener(screener_id):
    delete_custom_screener_by_id(screener_id, current_user.id)
    flash("Custom screener deleted.")
    return redirect(url_for("create"))


@app.route("/create/run/<int:screener_id>")
@login_required
def run_custom_screener(screener_id):
    screener = find_custom_screener(screener_id, current_user.id)
    if not screener:
        flash("Screener not found.")
        return redirect(url_for("create"))

    results = run_custom_screener_rules(screener)

    return render_template(
        "screeners.html",
        screener_list=[
            {"label": "Bullish Stocks", "type": "bullish"},
            {"label": "Bearish Stocks", "type": "bearish"},
            {"label": "Breakout Stocks", "type": "breakout"},
            {"label": "High Volume Stocks", "type": "high_volume"},
            {"label": "Above MA20 Stocks", "type": "above_ma20"}
        ],
        screener_title=f"Custom Screener: {screener['name']}",
        screener_results=results,
        active_type="custom"
    )


# -------------------- SCREENERS --------------------

@app.route("/screeners")
def screeners():
    screener_type = request.args.get("type")
    screener_results = []
    screener_title = None

    screener_map = {
        "bullish": "Bullish Stocks",
        "bearish": "Bearish Stocks",
        "breakout": "Breakout Stocks",
        "high_volume": "High Volume Stocks",
        "above_ma20": "Above MA20 Stocks"
    }

    if screener_type in screener_map:
        screener_results = get_built_in_screener_results(screener_type)
        screener_title = screener_map[screener_type]

    screener_list = [
        {"label": "Bullish Stocks", "type": "bullish"},
        {"label": "Bearish Stocks", "type": "bearish"},
        {"label": "Breakout Stocks", "type": "breakout"},
        {"label": "High Volume Stocks", "type": "high_volume"},
        {"label": "Above MA20 Stocks", "type": "above_ma20"}
    ]

    return render_template(
        "screeners.html",
        screener_list=screener_list,
        screener_results=screener_results,
        screener_title=screener_title,
        active_type=screener_type
    )


@app.route("/insights")
def insights():
    insights = [
        "Use multiple prediction techniques for more balanced stock analysis.",
        "Do not rely only on one-day predictions for investment decisions.",
        "Watch volume, trend, and fundamentals together before taking action."
    ]
    return render_template("insights.html", insights=insights)


# -------------------- COMPARE --------------------

@app.route("/compare", methods=["GET", "POST"])
def compare():
    stock1 = None
    stock2 = None
    result1 = None
    result2 = None
    error = None

    if request.method == "POST":
        stock1 = request.form.get("stock1", "").strip().upper()
        stock2 = request.form.get("stock2", "").strip().upper()

        if not stock1 or not stock2:
            error = "Please enter both stock symbols."
        else:
            result1 = build_compare_data(stock1)
            result2 = build_compare_data(stock2)

            if result1 is None or result2 is None:
                error = "Could not fetch one or both stocks."

    return render_template(
        "compare.html",
        stock1=stock1,
        stock2=stock2,
        result1=result1,
        result2=result2,
        error=error
    )


# -------------------- PORTFOLIO --------------------

@app.route("/portfolio", methods=["GET", "POST"])
@login_required
def portfolio():
    if request.method == "POST":
        symbol = request.form.get("symbol", "").strip().upper()
        quantity_raw = request.form.get("quantity", "").strip()
        buy_price_raw = request.form.get("buy_price", "").strip()

        try:
            quantity = float(quantity_raw)
            buy_price = float(buy_price_raw)
        except Exception:
            flash("Please enter valid quantity and buy price.")
            return redirect(url_for("portfolio"))

        if not symbol:
            flash("Please enter a stock symbol.")
            return redirect(url_for("portfolio"))

        add_portfolio_item(current_user.id, symbol, quantity, buy_price)
        flash("Stock added to portfolio.")
        return redirect(url_for("portfolio"))

    items = get_user_portfolio(current_user.id)
    enriched = []

    total_invested = 0.0
    total_current = 0.0

    for item in items:
        snapshot = fetch_latest_snapshot(item["symbol"])
        current_price = snapshot["close_price"] if snapshot else None

        invested_value = item["quantity"] * item["buy_price"]
        current_value = item["quantity"] * current_price if current_price is not None else None
        profit_loss = (current_value - invested_value) if current_value is not None else None
        return_pct = ((profit_loss / invested_value) * 100) if current_value is not None and invested_value != 0 else None

        total_invested += invested_value
        if current_value is not None:
            total_current += current_value

        enriched.append({
            **item,
            "current_price": current_price,
            "invested_value": round(invested_value, 2),
            "current_value": round(current_value, 2) if current_value is not None else None,
            "profit_loss": round(profit_loss, 2) if profit_loss is not None else None,
            "return_pct": round(return_pct, 2) if return_pct is not None else None
        })

    total_profit_loss = total_current - total_invested
    total_return_pct = ((total_profit_loss / total_invested) * 100) if total_invested != 0 else 0

    return render_template(
        "portfolio.html",
        items=enriched,
        total_invested=round(total_invested, 2),
        total_current=round(total_current, 2),
        total_profit_loss=round(total_profit_loss, 2),
        total_return_pct=round(total_return_pct, 2)
    )


@app.route("/portfolio/delete/<int:item_id>")
@login_required
def delete_portfolio_item(item_id):
    delete_portfolio_item_by_id(item_id, current_user.id)
    flash("Portfolio item deleted.")
    return redirect(url_for("portfolio"))


# -------------------- ALERTS --------------------

@app.route("/alerts", methods=["GET", "POST"])
@login_required
def alerts():
    if request.method == "POST":
        symbol = request.form.get("symbol", "").strip().upper()
        condition = request.form.get("condition", "").strip()
        target_price_raw = request.form.get("target_price", "").strip()

        try:
            target_price = float(target_price_raw)
        except Exception:
            flash("Please enter a valid target price.")
            return redirect(url_for("alerts"))

        if not symbol or condition not in ["above", "below"]:
            flash("Please fill alert details correctly.")
            return redirect(url_for("alerts"))

        add_alert(current_user.id, symbol, condition, target_price)
        flash("Alert created successfully.")
        return redirect(url_for("alerts"))

    user_alerts = get_user_alerts(current_user.id)
    evaluated_alerts = [evaluate_alert_status(a) for a in user_alerts]

    return render_template("alerts.html", alerts=evaluated_alerts)


@app.route("/alerts/delete/<int:alert_id>")
@login_required
def delete_alert(alert_id):
    delete_alert_by_id(alert_id, current_user.id)
    flash("Alert deleted.")
    return redirect(url_for("alerts"))


# -------------------- SEARCH --------------------

@app.route("/search", methods=["GET", "POST"])
def search():
    stock = request.args.get("stock") or request.form.get("stock")

    if not stock:
        flash("Please enter a stock symbol.")
        return redirect(url_for("home"))

    stock = stock.strip().upper()
    return redirect(url_for("stock_detail", symbol=stock))


# -------------------- WATCHLIST --------------------

@app.route("/watchlist")
@login_required
def watchlist():
    items = Watchlist.query.filter_by(user_id=current_user.id).order_by(Watchlist.added_at.desc()).all()
    return render_template("watchlist.html", items=items)


@app.route("/watchlist/add/<symbol>")
@login_required
def add_to_watchlist(symbol):
    symbol = symbol.upper()

    existing = Watchlist.query.filter_by(stock_symbol=symbol, user_id=current_user.id).first()
    if not existing:
        item = Watchlist(stock_symbol=symbol, user_id=current_user.id)
        db.session.add(item)
        db.session.commit()
        flash(f"{symbol} added to watchlist.")
    else:
        flash(f"{symbol} is already in your watchlist.")

    return redirect(url_for("stock_detail", symbol=symbol))


@app.route("/watchlist/remove/<symbol>")
@login_required
def remove_from_watchlist(symbol):
    symbol = symbol.upper()

    item = Watchlist.query.filter_by(stock_symbol=symbol, user_id=current_user.id).first()
    if item:
        db.session.delete(item)
        db.session.commit()
        flash(f"{symbol} removed from watchlist.")

    return redirect(url_for("stock_detail", symbol=symbol))


# -------------------- STOCK DETAIL --------------------

@app.route("/stock/<symbol>")
def stock_detail(symbol):
    symbol = symbol.upper()
    error = None
    graph = None

    open_price = None
    high_price = None
    low_price = None
    close_price = None
    prev_close = None
    price_change = None
    percent_change = None
    latest_date = None

    lr_pred = None
    arima_pred = None
    dl_pred = None
    avg_pred = None
    signal = None
    expected_move = None
    expected_move_percent = None
    confidence = None
    agreement_score = None
    watchlisted = False

    rsi_value = None
    macd_value = None
    macd_signal_value = None
    boll_upper = None
    boll_lower = None
    explanation_summary = None
    explanation_reasons = []

    articles = []

    try:
        data = yf.download(
            symbol,
            period="6mo",
            auto_adjust=False,
            progress=False,
            multi_level_index=False
        )

        if data.empty:
            error = "No data found for this stock."
            return render_template("stock_detail.html", stock=symbol, error=error)

        data = data.dropna(subset=["Open", "High", "Low", "Close", "Volume"])

        if len(data) < 30:
            error = "Not enough data found for analysis."
            return render_template("stock_detail.html", stock=symbol, error=error)

        data["MA20"] = data["Close"].rolling(window=20).mean()
        data["RSI"] = calculate_rsi(data["Close"])

        macd_line, signal_line, histogram = calculate_macd(data["Close"])
        data["MACD"] = macd_line
        data["MACD_SIGNAL"] = signal_line

        upper_band, lower_band = calculate_bollinger_bands(data["Close"])
        data["BOLL_UPPER"] = upper_band
        data["BOLL_LOWER"] = lower_band

        latest = data.iloc[-1]
        previous = data.iloc[-2]

        open_price = float(latest["Open"])
        high_price = float(latest["High"])
        low_price = float(latest["Low"])
        close_price = float(latest["Close"])
        prev_close = float(previous["Close"])

        price_change = close_price - prev_close
        percent_change = (price_change / prev_close) * 100 if prev_close != 0 else 0
        latest_date = data.index[-1].strftime("%d %b %Y")

        prices = data["Close"].astype(float).to_numpy()

        X = np.arange(len(prices)).reshape(-1, 1)
        lr_model = LinearRegression()
        lr_model.fit(X, prices)
        lr_prediction = lr_model.predict([[len(prices)]])
        lr_pred = float(lr_prediction[0])

        try:
            arima_model = ARIMA(prices, order=(5, 1, 0))
            arima_fit = arima_model.fit()
            forecast = arima_fit.forecast(steps=1)
            arima_pred = float(forecast[0])
        except Exception:
            arima_pred = None

        dl_pred = safe_dl_prediction(prices)

        avg_pred, expected_move, expected_move_percent, signal, confidence, agreement_score = build_signal(
            close_price, lr_pred, arima_pred, dl_pred
        )

        ma20_value = float(latest["MA20"]) if not np.isnan(latest["MA20"]) else None
        rsi_value = float(latest["RSI"]) if not np.isnan(latest["RSI"]) else None
        macd_value = float(latest["MACD"]) if not np.isnan(latest["MACD"]) else None
        macd_signal_value = float(latest["MACD_SIGNAL"]) if not np.isnan(latest["MACD_SIGNAL"]) else None
        boll_upper = float(latest["BOLL_UPPER"]) if not np.isnan(latest["BOLL_UPPER"]) else None
        boll_lower = float(latest["BOLL_LOWER"]) if not np.isnan(latest["BOLL_LOWER"]) else None

        explanation_summary, explanation_reasons = build_prediction_explanation(
            close_price=close_price,
            avg_pred=avg_pred,
            signal=signal,
            confidence=confidence,
            agreement_score=agreement_score,
            ma20=ma20_value,
            rsi=rsi_value,
            macd=macd_value,
            macd_signal=macd_signal_value
        )

        fig = go.Figure()

        fig.add_trace(go.Candlestick(
            x=data.index,
            open=data["Open"],
            high=data["High"],
            low=data["Low"],
            close=data["Close"],
            name="Candlestick"
        ))

        fig.add_trace(go.Scatter(
            x=data.index,
            y=data["MA20"],
            mode="lines",
            name="20-Day MA",
            line=dict(width=2)
        ))

        fig.add_trace(go.Scatter(
            x=data.index,
            y=data["BOLL_UPPER"],
            mode="lines",
            name="Bollinger Upper",
            line=dict(width=1, dash="dot")
        ))

        fig.add_trace(go.Scatter(
            x=data.index,
            y=data["BOLL_LOWER"],
            mode="lines",
            name="Bollinger Lower",
            line=dict(width=1, dash="dot")
        ))

        fig.add_trace(go.Bar(
            x=data.index,
            y=data["Volume"],
            name="Volume",
            yaxis="y2",
            opacity=0.3
        ))

        fig.update_layout(
            title=f"{symbol} Stock Analysis",
            template="plotly_dark",
            xaxis_title="Date",
            yaxis_title="Price",
            height=700,
            hovermode="x unified",
            xaxis=dict(
                rangeslider=dict(visible=False),
                tickformat="%d %b %Y",
                showgrid=True
            ),
            yaxis=dict(
                title="Price",
                showgrid=True
            ),
            yaxis2=dict(
                title="Volume",
                overlaying="y",
                side="right",
                showgrid=False
            ),
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="right",
                x=1
            ),
            margin=dict(l=40, r=40, t=70, b=40)
        )

        graph = fig.to_html(full_html=False)

        articles = get_live_news(query=symbol, category="business", language="en", page_size=6)

        if current_user.is_authenticated:
            watchlisted = is_in_watchlist(symbol, current_user.id)

    except Exception as e:
        error = str(e)

    return render_template(
        "stock_detail.html",
        stock=symbol,
        graph=graph,
        open_price=open_price,
        high_price=high_price,
        low_price=low_price,
        close_price=close_price,
        prev_close=prev_close,
        price_change=price_change,
        percent_change=percent_change,
        latest_date=latest_date,
        lr_pred=lr_pred,
        arima_pred=arima_pred,
        dl_pred=dl_pred,
        avg_pred=avg_pred,
        signal=signal,
        expected_move=expected_move,
        expected_move_percent=expected_move_percent,
        confidence=confidence,
        agreement_score=agreement_score,
        watchlisted=watchlisted,
        articles=articles,
        error=error,
        rsi_value=rsi_value,
        macd_value=macd_value,
        macd_signal_value=macd_signal_value,
        boll_upper=boll_upper,
        boll_lower=boll_lower,
        explanation_summary=explanation_summary,
        explanation_reasons=explanation_reasons
    )


# -------------------- DASHBOARD --------------------

@app.route("/dashboard", methods=["GET", "POST"])
@login_required
def dashboard():
    graph = None
    prediction = None
    lr_pred = None
    arima_pred = None
    avg_pred = None
    signal = None
    confidence = None
    agreement_score = None
    stock = None

    open_price = None
    high_price = None
    low_price = None
    close_price = None
    error = None

    if request.method == "POST":
        stock = request.form["stock"].strip().upper()

        try:
            data = yf.download(
                stock,
                period="6mo",
                auto_adjust=False,
                progress=False,
                multi_level_index=False
            )

            if data.empty:
                error = "No data found for this stock symbol."
                return render_template(
                    "dashboard.html",
                    graph=graph,
                    prediction=prediction,
                    lr_pred=lr_pred,
                    arima_pred=arima_pred,
                    avg_pred=avg_pred,
                    signal=signal,
                    confidence=confidence,
                    agreement_score=agreement_score,
                    open_price=open_price,
                    high_price=high_price,
                    low_price=low_price,
                    close_price=close_price,
                    stock=stock,
                    error=error
                )

            data = data.dropna(subset=["Open", "High", "Low", "Close"])

            if len(data) < 5:
                error = "Not enough stock data to make prediction."
                return render_template(
                    "dashboard.html",
                    graph=graph,
                    prediction=prediction,
                    lr_pred=lr_pred,
                    arima_pred=arima_pred,
                    avg_pred=avg_pred,
                    signal=signal,
                    confidence=confidence,
                    agreement_score=agreement_score,
                    open_price=open_price,
                    high_price=high_price,
                    low_price=low_price,
                    close_price=close_price,
                    stock=stock,
                    error=error
                )

            prices = data["Close"].astype(float).to_numpy()
            latest = data.iloc[-1]

            open_price = float(latest["Open"])
            high_price = float(latest["High"])
            low_price = float(latest["Low"])
            close_price = float(latest["Close"])

            X = np.arange(len(prices)).reshape(-1, 1)
            lr = LinearRegression()
            lr.fit(X, prices)
            lr_prediction = lr.predict([[len(prices)]])
            lr_pred = float(lr_prediction[0])

            try:
                arima_model = ARIMA(prices, order=(5, 1, 0))
                arima_fit = arima_model.fit()
                forecast = arima_fit.forecast(steps=1)
                arima_pred = float(forecast[0])
            except Exception:
                arima_pred = None

            prediction = safe_dl_prediction(prices)

            avg_pred, _, _, signal, confidence, agreement_score = build_signal(
                close_price, lr_pred, arima_pred, prediction
            )

            new_prediction = Prediction(
                stock_symbol=stock,
                open_price=open_price,
                high_price=high_price,
                low_price=low_price,
                close_price=close_price,
                lr_pred=lr_pred,
                arima_pred=arima_pred,
                dl_pred=prediction,
                avg_pred=avg_pred,
                signal=signal,
                confidence=confidence,
                agreement_score=agreement_score,
                user_id=current_user.id
            )
            db.session.add(new_prediction)
            db.session.commit()

            fig = go.Figure()
            fig.add_trace(go.Candlestick(
                x=data.index,
                open=data["Open"],
                high=data["High"],
                low=data["Low"],
                close=data["Close"],
                name="Price"
            ))

            fig.update_layout(
                title=f"{stock} Stock Chart",
                template="plotly_dark",
                xaxis_title="Date",
                yaxis_title="Price",
                height=600
            )

            graph = fig.to_html(full_html=False)

        except Exception as e:
            error = str(e)

    return render_template(
        "dashboard.html",
        graph=graph,
        prediction=prediction,
        lr_pred=lr_pred,
        arima_pred=arima_pred,
        avg_pred=avg_pred,
        signal=signal,
        confidence=confidence,
        agreement_score=agreement_score,
        open_price=open_price,
        high_price=high_price,
        low_price=low_price,
        close_price=close_price,
        stock=stock,
        error=error
    )


# -------------------- HISTORY --------------------

@app.route("/history")
@login_required
def history():
    predictions = Prediction.query.filter_by(user_id=current_user.id).order_by(Prediction.created_at.desc()).all()
    return render_template("history.html", predictions=predictions)


@app.route("/history/export")
@login_required
def export_history():
    predictions = Prediction.query.filter_by(user_id=current_user.id).order_by(Prediction.created_at.desc()).all()

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow([
        "Stock", "Open", "High", "Low", "Close", "LR", "ARIMA", "DL",
        "Average", "Signal", "Confidence", "Agreement Score", "Created At"
    ])

    for p in predictions:
        writer.writerow([
            p.stock_symbol, p.open_price, p.high_price, p.low_price, p.close_price,
            p.lr_pred, p.arima_pred, p.dl_pred, p.avg_pred, p.signal,
            p.confidence, p.agreement_score, p.created_at
        ])

    csv_data = output.getvalue()
    output.close()

    return Response(
        csv_data,
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=prediction_history.csv"}
    )


# -------------------- MAIN --------------------

if __name__ == "__main__":
    with app.app_context():
        db.create_all()
    app.run(debug=True)