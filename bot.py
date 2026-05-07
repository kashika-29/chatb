import re
import os
from datetime import datetime, timedelta

import matplotlib.pyplot as plt
import pandas as pd
import requests
import streamlit as st
import yfinance as yf

try:
    from textblob import TextBlob
except Exception:
    TextBlob = None

NEWS_API_KEY = os.getenv("NEWS_API_KEY", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

COMPANY_ALIASES = {
    "tesla": "TSLA",
    "apple": "AAPL",
    "microsoft": "MSFT",
    "google": "GOOGL",
    "alphabet": "GOOGL",
    "amazon": "AMZN",
    "meta": "META",
    "nvidia": "NVDA",
    "reliance": "RELIANCE.NS",
    "reliance industries": "RELIANCE.NS",
    "infosys": "INFY.NS",
    "tcs": "TCS.NS",
    "tata consultancy services": "TCS.NS",
    "hdfc": "HDFCBANK.NS",
    "hdfc bank": "HDFCBANK.NS",
    "icici": "ICICIBANK.NS",
    "icici bank": "ICICIBANK.NS",
    "state bank of india": "SBIN.NS",
    "sbi": "SBIN.NS",
    "bharti airtel": "BHARTIARTL.NS",
    "airtel": "BHARTIARTL.NS",
    "itc": "ITC.NS",
    "wipro": "WIPRO.NS",
    "axis bank": "AXISBANK.NS",
    "kotak": "KOTAKBANK.NS",
    "kotak mahindra bank": "KOTAKBANK.NS",
    "larsen and toubro": "LT.NS",
    "l&t": "LT.NS",
    "lt": "LT.NS",
    "bajaj finance": "BAJFINANCE.NS",
    "asian paints": "ASIANPAINT.NS",
    "maruti": "MARUTI.NS",
    "maruti suzuki": "MARUTI.NS",
    "sun pharma": "SUNPHARMA.NS",
    "ultratech cement": "ULTRACEMCO.NS",
    "hindustan unilever": "HINDUNILVR.NS",
}

NSE_DEFAULT_SUFFIX = {
    "RELIANCE": "RELIANCE.NS",
    "INFY": "INFY.NS",
    "TCS": "TCS.NS",
    "HDFCBANK": "HDFCBANK.NS",
    "ICICIBANK": "ICICIBANK.NS",
    "SBIN": "SBIN.NS",
    "BHARTIARTL": "BHARTIARTL.NS",
    "ITC": "ITC.NS",
    "WIPRO": "WIPRO.NS",
    "AXISBANK": "AXISBANK.NS",
    "KOTAKBANK": "KOTAKBANK.NS",
    "LT": "LT.NS",
    "BAJFINANCE": "BAJFINANCE.NS",
    "ASIANPAINT": "ASIANPAINT.NS",
    "MARUTI": "MARUTI.NS",
    "SUNPHARMA": "SUNPHARMA.NS",
    "ULTRACEMCO": "ULTRACEMCO.NS",
    "HINDUNILVR": "HINDUNILVR.NS",
}


def init_state():
    defaults = {
        "messages": [
            {
                "role": "assistant",
                "content": "Hello! I am your stock sentiment assistant. Ask me about a stock, compare two stocks, or check market mood.",
            }
        ],
        "input_text": "",
        "portfolio_input": "AAPL, TSLA, RELIANCE.NS",
        "last_analysis": {},
        "portfolio_result": None,
        "theme_mode": "dark",
        "pending_query": "",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def is_demo_mode():
    return not NEWS_API_KEY.strip() and not OPENAI_API_KEY.strip() and not GEMINI_API_KEY.strip()


def get_theme_colors():
    if st.session_state.get("theme_mode", "dark") == "light":
        return {
            "bg": "#8A9A5B",
            "card": "#3F4F2A",
            "text": "#F8FAFC",
            "box_text": "#FFFFFF",
            "muted": "#ECFDF5",
            "grid": "#6B7D3E",
        }
    return {
        "bg": "#0E1117",
        "card": "#1A1F2B",
        "text": "#E5E7EB",
        "box_text": "#E5E7EB",
        "muted": "#9CA3AF",
        "grid": "#374151",
    }


def apply_theme_styles():
    colors = get_theme_colors()
    st.markdown(
        f"""
        <style>
            .stApp {{
                background-color: {colors["bg"]};
                color: {colors["text"]};
            }}
            [data-testid="stHeader"] {{
                background: transparent;
            }}
            .stMarkdown, .stCaption, label, p, div, span {{
                color: {colors["text"]};
            }}
            [data-testid="stMetricValue"], [data-testid="stMetricLabel"],
            [data-testid="stMetricDelta"] {{
                color: {colors["box_text"]};
            }}
            [data-testid="stDataFrame"], [data-testid="stExpander"],
            [data-testid="stChatMessage"], [data-testid="stForm"] {{
                background-color: {colors["card"]};
                border-radius: 10px;
                padding: 0.35rem 0.5rem;
            }}
            [data-testid="stDataFrame"] div, [data-testid="stExpander"] div,
            [data-testid="stChatMessage"] div, [data-testid="stForm"] div {{
                color: {colors["box_text"]};
            }}
            div[data-baseweb="input"] > div,
            div[data-baseweb="textarea"] > div {{
                background-color: {colors["card"]} !important;
            }}
            div[data-baseweb="input"] input,
            div[data-baseweb="textarea"] textarea {{
                color: {colors["box_text"]} !important;
            }}
            .stButton > button {{
                background-color: {colors["card"]};
                color: {colors["box_text"]};
                border: 1px solid {colors["grid"]};
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# def render_theme_toggle():
#     light_mode = st.toggle(
#         "Light Mode",
#         value=st.session_state.get("theme_mode", "dark") == "light",
#         key="theme_toggle",
#     )
#     st.session_state["theme_mode"] = "light" if light_mode else "dark"
def render_theme_toggle():
    light_mode = st.toggle(
        "Dark Mode",
        value=st.session_state.get("theme_mode", "dark") == "light",
        key="theme_toggle"
    )
    st.session_state["theme_mode"] = "light" if light_mode else "dark"


def queue_auto_query(query_text):
    st.session_state["pending_query"] = query_text
    st.rerun()


def normalize_symbol(text):
    stripped = text.strip().lower()
    if stripped in COMPANY_ALIASES:
        return COMPANY_ALIASES[stripped]
    cleaned = re.sub(r"[^A-Za-z\.\-]", "", text).upper()
    if cleaned in NSE_DEFAULT_SUFFIX:
        return NSE_DEFAULT_SUFFIX[cleaned]
    if len(cleaned) >= 1:
        return cleaned
    return text.strip().upper()


def extract_symbols(query):
    lowered = query.lower()
    alias_candidates = []
    for name, symbol in COMPANY_ALIASES.items():
        if re.search(rf"\b{re.escape(name)}\b", lowered):
            alias_candidates.append(symbol)
    explicit = re.findall(r"\b[A-Z]{1,6}(?:\.[A-Z]{1,3})?\b", query)
    explicit = [normalize_symbol(x) for x in explicit if x.lower() not in {"i", "a"}]
    symbols = []
    for sym in alias_candidates + explicit:
        if sym and sym not in symbols:
            symbols.append(sym)
    return symbols


def is_compare_query(query):
    lowered = query.lower()
    return any(x in lowered for x in ["compare", "vs", "versus", "better than", "difference between"])


def get_stock_data(symbol, period="30d", interval="1d"):
    try:
        ticker = yf.Ticker(symbol)
        history = ticker.history(period=period, interval=interval, auto_adjust=False)
        if history.empty:
            return {"ok": False, "error": f"No data available for {symbol}", "symbol": symbol}
        info = ticker.info if isinstance(ticker.info, dict) else {}
        current_price = float(history["Close"].iloc[-1])
        prev_close = float(history["Close"].iloc[-2]) if len(history) > 1 else current_price
        change_pct = ((current_price - prev_close) / prev_close * 100) if prev_close else 0
        day_high = float(history["High"].iloc[-1])
        day_low = float(history["Low"].iloc[-1])
        company = info.get("shortName") or info.get("longName") or symbol
        result = {
            "ok": True,
            "symbol": symbol,
            "company": company,
            "current_price": current_price,
            "change_pct": change_pct,
            "day_high": day_high,
            "day_low": day_low,
            "currency": info.get("currency", "USD"),
            "history": history.reset_index(),
        }
        return result
    except Exception as e:
        return {"ok": False, "error": str(e), "symbol": symbol}


def get_news(symbol, company_name, max_items=5):
    query = company_name if company_name and company_name != symbol else symbol
    if NEWS_API_KEY.strip():
        try:
            url = "https://newsapi.org/v2/everything"
            params = {
                "q": query,
                "sortBy": "publishedAt",
                "language": "en",
                "pageSize": max_items,
                "apiKey": NEWS_API_KEY.strip(),
            }
            response = requests.get(url, params=params, timeout=12)
            response.raise_for_status()
            payload = response.json()
            articles = payload.get("articles", [])
            news_items = []
            for article in articles[:max_items]:
                title = (article.get("title") or "").strip()
                desc = (article.get("description") or "").strip()
                source = ((article.get("source") or {}).get("name") or "Unknown").strip()
                published = article.get("publishedAt", "")
                if title:
                    news_items.append(
                        {
                            "headline": title,
                            "summary": desc,
                            "source": source,
                            "published_at": published,
                        }
                    )
            if news_items:
                return news_items
        except Exception:
            pass
    now = datetime.utcnow()
    mock = [
        {
            "headline": f"{query} sees mixed analyst outlook amid broader market volatility",
            "summary": f"Market participants are watching {query} closely as sector sentiment shifts.",
            "source": "Market Desk",
            "published_at": (now - timedelta(hours=2)).isoformat(),
        },
        {
            "headline": f"{query} reports strategic business update with focus on growth",
            "summary": f"The latest update has created discussion about {query}'s near-term momentum.",
            "source": "Finance Brief",
            "published_at": (now - timedelta(hours=5)).isoformat(),
        },
        {
            "headline": f"Investors react to macro trends affecting {query}",
            "summary": f"Interest rates and demand conditions are influencing expectations for {query}.",
            "source": "Daily Markets",
            "published_at": (now - timedelta(hours=8)).isoformat(),
        },
        {
            "headline": f"{query} in focus as traders evaluate valuation levels",
            "summary": f"Analysts highlight valuation, earnings trajectory, and sector competition.",
            "source": "Global Equity Wire",
            "published_at": (now - timedelta(hours=11)).isoformat(),
        },
        {
            "headline": f"Institutional activity around {query} remains active",
            "summary": f"Flows and positioning data suggest continued attention from large investors.",
            "source": "Ticker Bulletin",
            "published_at": (now - timedelta(hours=14)).isoformat(),
        },
    ]
    return mock[:max_items]


def sentiment_polarity(text):
    if not text.strip():
        return 0.0
    if TextBlob is not None:
        try:
            return float(TextBlob(text).sentiment.polarity)
        except Exception:
            pass
    positive_words = {
        "gain",
        "gains",
        "growth",
        "up",
        "surge",
        "beat",
        "strong",
        "improve",
        "bullish",
        "optimistic",
        "profit",
        "record",
        "expands",
    }
    negative_words = {
        "fall",
        "falls",
        "down",
        "drop",
        "weak",
        "miss",
        "decline",
        "bearish",
        "risk",
        "loss",
        "lawsuit",
        "cuts",
        "slows",
    }
    words = re.findall(r"[a-zA-Z]+", text.lower())
    if not words:
        return 0.0
    pos = sum(1 for w in words if w in positive_words)
    neg = sum(1 for w in words if w in negative_words)
    score = (pos - neg) / max(len(words), 1)
    return max(min(score * 5, 1), -1)


def analyze_sentiment(news_items):
    if not news_items:
        return {
            "label": "Neutral",
            "score_0_100": 50,
            "polarity": 0,
            "distribution": {"Positive": 0, "Neutral": 1, "Negative": 0},
            "item_scores": [],
        }
    item_scores = []
    distribution = {"Positive": 0, "Neutral": 0, "Negative": 0}
    for item in news_items:
        text = f"{item.get('headline', '')}. {item.get('summary', '')}"
        pol = sentiment_polarity(text)
        if pol > 0.1:
            label = "Positive"
        elif pol < -0.1:
            label = "Negative"
        else:
            label = "Neutral"
        distribution[label] += 1
        item_scores.append({"headline": item.get("headline", ""), "polarity": pol, "label": label})
    avg_pol = sum(x["polarity"] for x in item_scores) / len(item_scores)
    score = int(round((avg_pol + 1) * 50))
    if avg_pol > 0.12:
        label = "Positive"
    elif avg_pol < -0.12:
        label = "Negative"
    else:
        label = "Neutral"
    return {
        "label": label,
        "score_0_100": score,
        "polarity": avg_pol,
        "distribution": distribution,
        "item_scores": item_scores,
    }


def summarize_news(news_items, sentiment_label):
    if not news_items:
        return "No fresh news found, so sentiment appears balanced with limited directional signal."
    picks = news_items[:5]
    headlines = [f"- {n['headline']}" for n in picks]
    if sentiment_label == "Positive":
        impact = "Recent headlines tilt optimistic and may support short-term confidence if price action confirms."
    elif sentiment_label == "Negative":
        impact = "Recent headlines lean cautious and may pressure sentiment until stronger positive triggers appear."
    else:
        impact = "Headlines look mixed, suggesting range-bound behavior unless a stronger catalyst emerges."
    return "\n".join(headlines) + f"\n\nImpact view: {impact}"


def call_openai_model(prompt):
    url = "https://api.openai.com/v1/chat/completions"
    headers = {"Authorization": f"Bearer {OPENAI_API_KEY.strip()}", "Content-Type": "application/json"}
    payload = {
        "model": "gpt-4o-mini",
        "messages": [
            {
                "role": "system",
                "content": "You are a financial assistant. Explain clearly, avoid direct buy/sell advice, and include uncertainty notes.",
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.5,
    }
    response = requests.post(url, headers=headers, json=payload, timeout=20)
    response.raise_for_status()
    data = response.json()
    return data["choices"][0]["message"]["content"]


def call_gemini_model(prompt):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent?key={GEMINI_API_KEY.strip()}"
    payload = {"contents": [{"parts": [{"text": prompt}]}]}
    response = requests.post(url, json=payload, timeout=20)
    response.raise_for_status()
    data = response.json()
    return data["candidates"][0]["content"]["parts"][0]["text"]


def generate_response(user_query, analysis_bundle):
    stock = analysis_bundle.get("stock", {})
    sentiment = analysis_bundle.get("sentiment", {})
    news = analysis_bundle.get("news", [])
    comparison = analysis_bundle.get("comparison")
    if comparison:
        left, right = comparison["left"], comparison["right"]
        summary = (
            f"{left['symbol']} is at {left['current_price']:.2f} ({left['change_pct']:+.2f}%), "
            f"while {right['symbol']} is at {right['current_price']:.2f} ({right['change_pct']:+.2f}%). "
            f"Sentiment currently looks {left['sentiment_label']} for {left['symbol']} and {right['sentiment_label']} for {right['symbol']}. "
            "Neither metric alone is enough for a decision; combine this with business quality, valuations, and your risk tolerance."
        )
        return summary
    prompt = (
        f"User question: {user_query}\n"
        f"Stock: {stock.get('symbol')} ({stock.get('company')})\n"
        f"Current price: {stock.get('current_price')}\n"
        f"Daily move %: {stock.get('change_pct')}\n"
        f"Day high/low: {stock.get('day_high')} / {stock.get('day_low')}\n"
        f"Sentiment: {sentiment.get('label')} ({sentiment.get('score_0_100')}/100)\n"
        f"News headlines: {[n.get('headline') for n in news[:5]]}\n"
        "Write a concise assistant response in plain English, no direct financial advice."
    )
    if OPENAI_API_KEY.strip():
        try:
            return call_openai_model(prompt)
        except Exception:
            pass
    if GEMINI_API_KEY.strip():
        try:
            return call_gemini_model(prompt)
        except Exception:
            pass
    direction = "upward momentum" if stock.get("change_pct", 0) > 0 else "downward pressure"
    sentiment_line = sentiment.get("label", "Neutral")
    caution = "This is informational and not financial advice."
    return (
        f"{stock.get('company', stock.get('symbol'))} is showing {direction} today with a move of "
        f"{stock.get('change_pct', 0):+.2f}% at {stock.get('current_price', 0):.2f}. "
        f"News sentiment is {sentiment_line} with a score of {sentiment.get('score_0_100', 50)}/100. "
        f"Based on current signals, the stock may stay sensitive to headlines and broader market trends. {caution}"
    )


def render_stock_metrics(stock):
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Current Price", f"{stock['current_price']:.2f} {stock['currency']}")
    c2.metric("Price Change %", f"{stock['change_pct']:+.2f}%")
    c3.metric("Day High", f"{stock['day_high']:.2f}")
    c4.metric("Day Low", f"{stock['day_low']:.2f}")


def render_price_chart(stock):
    history = stock.get("history")
    if history is None or history.empty:
        return
    colors = get_theme_colors()
    df = history.copy()
    if "Date" in df.columns:
        x = pd.to_datetime(df["Date"])
    elif "Datetime" in df.columns:
        x = pd.to_datetime(df["Datetime"])
    else:
        x = pd.to_datetime(df.iloc[:, 0])
    y = df["Close"]
    fig, ax = plt.subplots(figsize=(8, 3.2))
    fig.patch.set_facecolor(colors["bg"])
    ax.set_facecolor(colors["card"])
    ax.plot(x, y, linewidth=2, color="#60A5FA")
    ax.set_title(f"{stock['symbol']} - Last 30 Days")
    ax.set_xlabel("Date")
    ax.set_ylabel("Close")
    ax.grid(alpha=0.25, color=colors["grid"])
    ax.tick_params(colors=colors["text"])
    ax.title.set_color(colors["text"])
    ax.xaxis.label.set_color(colors["text"])
    ax.yaxis.label.set_color(colors["text"])
    for spine in ax.spines.values():
        spine.set_color(colors["grid"])
    st.pyplot(fig, clear_figure=True)


def render_sentiment_chart(sentiment):
    theme = get_theme_colors()
    dist = sentiment.get("distribution", {})
    labels = list(dist.keys())
    values = list(dist.values())
    fig, ax = plt.subplots(figsize=(6, 3))
    fig.patch.set_facecolor(theme["bg"])
    ax.set_facecolor(theme["card"])
    bar_colors = ["#34d399", "#9ca3af", "#f87171"]
    ax.bar(labels, values, color=bar_colors)
    ax.set_title("Sentiment Distribution")
    ax.set_ylabel("Count")
    ax.tick_params(colors=theme["text"])
    ax.title.set_color(theme["text"])
    ax.yaxis.label.set_color(theme["text"])
    st.pyplot(fig, clear_figure=True)


def render_news(news_items, sentiment):
    st.subheader("Latest News Snapshot")
    if not news_items:
        st.info("No recent articles found.")
        return
    for item in news_items[:5]:
        stamp = item.get("published_at", "")
        source = item.get("source", "Unknown")
        st.markdown(f"**{item.get('headline', '')}**")
        st.caption(f"{source} | {stamp}")
    st.markdown(summarize_news(news_items, sentiment.get("label", "Neutral")))


def analyze_single_stock(symbol, user_query):
    stock = get_stock_data(symbol)
    if not stock.get("ok"):
        return {"ok": False, "error": stock.get("error", "Unknown stock data error")}
    news_items = get_news(symbol, stock.get("company", symbol))
    sentiment = analyze_sentiment(news_items)
    answer = generate_response(user_query, {"stock": stock, "news": news_items, "sentiment": sentiment})
    return {"ok": True, "stock": stock, "news": news_items, "sentiment": sentiment, "answer": answer}


def analyze_comparison(symbol_a, symbol_b):
    left = get_stock_data(symbol_a)
    right = get_stock_data(symbol_b)
    if not left.get("ok") or not right.get("ok"):
        return {"ok": False, "error": "Unable to fetch one or both stocks for comparison."}
    left_sent = analyze_sentiment(get_news(symbol_a, left.get("company", symbol_a)))
    right_sent = analyze_sentiment(get_news(symbol_b, right.get("company", symbol_b)))
    comp = {
        "left": {
            "symbol": symbol_a,
            "current_price": left["current_price"],
            "change_pct": left["change_pct"],
            "sentiment_label": left_sent["label"],
            "sentiment_score": left_sent["score_0_100"],
        },
        "right": {
            "symbol": symbol_b,
            "current_price": right["current_price"],
            "change_pct": right["change_pct"],
            "sentiment_label": right_sent["label"],
            "sentiment_score": right_sent["score_0_100"],
        },
    }
    response = generate_response("Compare stocks", {"comparison": comp})
    return {"ok": True, "comparison": comp, "response": response}


def portfolio_overview(portfolio_symbols):
    rows = []
    for sym in portfolio_symbols:
        stock = get_stock_data(sym)
        if not stock.get("ok"):
            continue
        sentiment = analyze_sentiment(get_news(sym, stock.get("company", sym)))
        rows.append(
            {
                "Symbol": sym,
                "Price": round(stock["current_price"], 2),
                "Change %": round(stock["change_pct"], 2),
                "Sentiment": sentiment["label"],
                "Sentiment Score": sentiment["score_0_100"],
            }
        )
    if not rows:
        return None
    df = pd.DataFrame(rows)
    overall = int(df["Sentiment Score"].mean())
    return df, overall


def parse_user_intent(query):
    symbols = extract_symbols(query)
    if is_compare_query(query) and len(symbols) >= 2:
        return {"intent": "compare", "symbols": symbols[:2]}
    if symbols:
        return {"intent": "single", "symbol": symbols[0]}
    return {"intent": "none"}


def add_quick_suggestion_buttons():
    st.markdown("### Smart Suggestions")
    c1, c2 = st.columns(2)
    c3, c4 = st.columns(2)
    if c1.button("How is Reliance doing this week?", use_container_width=True):
        queue_auto_query("How is Reliance doing this week?")
    if c2.button("Compare TCS vs Infosys now", use_container_width=True):
        queue_auto_query("Compare TCS and Infosys")
    if c3.button("Is HDFC Bank sentiment positive today?", use_container_width=True):
        queue_auto_query("Is HDFC Bank sentiment positive today?")
    if c4.button("What is the latest view on Apple stock?", use_container_width=True):
        queue_auto_query("What is the latest view on Apple stock?")


def process_query(query):
    intent = parse_user_intent(query)
    if intent["intent"] == "compare":
        result = analyze_comparison(intent["symbols"][0], intent["symbols"][1])
        if not result.get("ok"):
            return {"answer": f"I could not compare these stocks right now: {result.get('error')}", "data": None}
        return {"answer": result["response"], "data": {"type": "comparison", **result}}
    if intent["intent"] == "single":
        result = analyze_single_stock(intent["symbol"], query)
        if not result.get("ok"):
            return {"answer": f"I could not analyze that stock: {result.get('error')}", "data": None}
        return {"answer": result["answer"], "data": {"type": "single", **result}}
    return {
        "answer": "Please include at least one stock name or ticker in your message, like TSLA, AAPL, Reliance, or Infosys.",
        "data": None,
    }


def render_chat():
    st.markdown("### Chat")
    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"],avatar="⭐"):
            st.markdown(msg["content"])


def submit_and_render_query(user_query):
    st.session_state["messages"].append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)
    with st.chat_message("assistant"):
        with st.spinner("Analyzing stock data, news, and sentiment..."):
            result = process_query(user_query)
        assistant_text = result["answer"]
        st.markdown(assistant_text)
        st.session_state["messages"].append({"role": "assistant", "content": assistant_text})
        data = result.get("data")
        st.session_state["last_analysis"] = data or {}


def main():
    st.set_page_config(page_title="Stock Market Sentiment Analysis Chatbot", page_icon="📈", layout="wide")
    init_state()
    apply_theme_styles()
    top_left, top_right = st.columns([5, 1])
    with top_left:
        st.title("Stock Market Sentiment Analysis Chatbot")
        st.caption("A smart system that combines news, social media, and AI to understand stock market mood.")
    with top_right:
        st.markdown("<div style='height: 0.8rem;'></div>", unsafe_allow_html=True)
        render_theme_toggle()

    if is_demo_mode():
        st.info("Running in Demo Mode (limited features)")

    add_quick_suggestion_buttons()

    st.markdown("### Portfolio Tracking")
    c1, c2 = st.columns([4, 1])
    with c1:
        st.session_state["portfolio_input"] = st.text_input(
            "Your stocks (comma-separated tickers)",
            value=st.session_state["portfolio_input"],
        )
    with c2:
        refresh = st.button("Refresh", use_container_width=True)
    if refresh:
        portfolio_symbols = [normalize_symbol(x) for x in st.session_state["portfolio_input"].split(",") if x.strip()]
        with st.spinner("Analyzing portfolio sentiment..."):
            st.session_state["portfolio_result"] = portfolio_overview(portfolio_symbols)
    if st.session_state["portfolio_result"] is not None:
        df, overall = st.session_state["portfolio_result"]
        st.metric("Portfolio Sentiment Score", f"{overall}/100")
        st.dataframe(df, use_container_width=True, hide_index=True)

    render_chat()
    if st.session_state.get("pending_query", "").strip():
        queued_query = st.session_state["pending_query"].strip()
        st.session_state["pending_query"] = ""
        submit_and_render_query(queued_query)

    with st.form("chat_form", clear_on_submit=True):
        user_input = st.text_input("Ask about stocks", value=st.session_state["input_text"], placeholder="Should I invest in Tesla?")
        submitted = st.form_submit_button("Send")
    st.session_state["input_text"] = ""

    if submitted and user_input.strip():
        submit_and_render_query(user_input.strip())

    analysis = st.session_state.get("last_analysis", {})
    if analysis:
        st.divider()
        st.markdown("### Analysis Dashboard")
        if analysis.get("type") == "single" and analysis.get("ok"):
            stock = analysis["stock"]
            sentiment = analysis["sentiment"]
            news_items = analysis["news"]
            st.subheader(f"{stock['company']} ({stock['symbol']})")
            render_stock_metrics(stock)
            col_left, col_right = st.columns([2, 1])
            with col_left:
                render_price_chart(stock)
            with col_right:
                st.metric("Sentiment", sentiment["label"])
                st.metric("Sentiment Score", f"{sentiment['score_0_100']}/100")
                render_sentiment_chart(sentiment)
            render_news(news_items, sentiment)
        if analysis.get("type") == "comparison" and analysis.get("ok"):
            st.subheader("Stock Comparison")
            comp = analysis["comparison"]
            left = comp["left"]
            right = comp["right"]
            c1, c2 = st.columns(2)
            with c1:
                st.markdown(f"**{left['symbol']}**")
                st.metric("Price", f"{left['current_price']:.2f}")
                st.metric("Change %", f"{left['change_pct']:+.2f}%")
                st.metric("Sentiment", f"{left['sentiment_label']} ({left['sentiment_score']}/100)")
            with c2:
                st.markdown(f"**{right['symbol']}**")
                st.metric("Price", f"{right['current_price']:.2f}")
                st.metric("Change %", f"{right['change_pct']:+.2f}%")
                st.metric("Sentiment", f"{right['sentiment_label']} ({right['sentiment_score']}/100)")


if __name__ == "__main__":
    main()