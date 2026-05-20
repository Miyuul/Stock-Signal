from __future__ import annotations

import os
import time
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Iterable
from urllib.parse import quote_plus
import xml.etree.ElementTree as ET

import altair as alt
import numpy as np
import pandas as pd
import requests
import streamlit as st
from dotenv import load_dotenv
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

import base64
import hashlib
import io
import json
import secrets
import smtplib
import sqlite3
from email.mime.image import MIMEImage
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    _HAS_MATPLOTLIB = True
except ImportError:
    _HAS_MATPLOTLIB = False

try:
    import praw
except ImportError:  # pragma: no cover
    praw = None


load_dotenv()


def cache_data(*args, **kwargs):
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
    except Exception:
        get_script_run_ctx = None

    if get_script_run_ctx is None or get_script_run_ctx() is None:
        def decorator(func):
            return func

        return decorator

    return st.cache_data(*args, **kwargs)


POLICY_TERMS = [
    "regulation",
    "lawsuit",
    "antitrust",
    "tariff",
    "sanctions",
    "election",
    "congress",
    "senate",
    "white house",
    "federal reserve",
    "subsidy",
    "export controls",
]

DEFAULT_WATCHLIST = "AAPL, MSFT, NVDA"
STOCK_CATEGORIES = {
    "Technology": ["AAPL", "MSFT", "GOOGL", "META", "AMZN", "CRM", "ORCL", "ADBE", "NOW", "SHOP"],
    "AI & Semiconductors": ["NVDA", "AMD", "AVGO", "TSM", "ASML", "QCOM", "MU", "INTC", "ARM", "SMCI"],
    "Financials": ["JPM", "BAC", "GS", "MS", "WFC", "C", "V", "MA", "AXP", "BLK"],
    "Healthcare": ["UNH", "LLY", "JNJ", "MRK", "ABBV", "PFE", "TMO", "ABT", "DHR", "ISRG"],
    "Biotech": ["MRNA", "GILD", "REGN", "VRTX", "BIIB", "EXAS", "ILMN", "RGEN", "INCY", "ALNY"],
    "Energy": ["XOM", "CVX", "COP", "SLB", "EOG", "MPC", "PSX", "OXY", "LNG", "VLO"],
    "Metals & Mining": ["NEM", "FCX", "GOLD", "AA", "CLF", "SCCO", "RIO", "BHP", "VALE", "TECK"],
    "Consumer": ["COST", "WMT", "HD", "MCD", "NKE", "SBUX", "TGT", "LOW", "DIS", "NFLX"],
    "Industrials & Defense": ["CAT", "GE", "BA", "LMT", "RTX", "NOC", "HON", "DE", "UPS", "UNP"],
    "Real Estate & Utilities": ["NEE", "DUK", "SO", "AEP", "D", "PLD", "AMT", "EQIX", "SPG", "O"],
    "Crypto & Fintech": ["COIN", "MSTR", "PYPL", "SQ", "HOOD", "MARA", "RIOT", "CLSK", "NU", "SOFI"],
    "ETFs": ["SPY", "QQQ", "DIA", "IWM", "XLK", "XLF", "XLE", "XLV", "XLI", "GLD", "SLV"],
}
# Larger candidate pools — dynamic ranking picks the best 6 each hour.
HOME_FEATURED = {
    "Big Tech": [
        "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META",
        "TSLA", "ORCL", "CRM", "ADBE", "NOW", "AMD",
    ],
    "Vanguard ETFs": [
        "VOO", "VTI", "VGT", "VYM", "BND", "VXUS",
        "VNQ", "VEA", "VB", "VO", "VUG", "VTV",
    ],
    "Broad Market ETFs": [
        "SPY", "QQQ", "DIA", "IWM", "GLD", "SLV",
        "XLK", "XLF", "XLE", "XLV", "XLI", "TLT",
    ],
    "Blue Chips": [
        "JPM", "V", "JNJ", "UNH", "XOM", "TSLA",
        "BAC", "WMT", "HD", "MA", "COST", "CVX", "KO", "MCD",
    ],
    "💎 Hidden Gems": [
        "PLTR", "IONQ", "RKLB", "CELH", "DUOL", "APP",
        "AXON", "SOUN", "HIMS", "CAVA", "RDDT", "HOOD",
        "SOFI", "AFRM", "JOBY", "ACHR",
    ],
    "📉 Bearish Watch": [
        "ZM", "SNAP", "LCID", "RIVN", "BYND", "PTON",
        "INTC", "PFE", "PARA", "VFC", "TWLO", "PINS",
        "DG", "DOCN", "CVNA",
    ],
}

_DB_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stock_signals.db")


def _db_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(_DB_FILE, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def _init_db() -> None:
    with _db_conn() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                username      TEXT    UNIQUE NOT NULL COLLATE NOCASE,
                password_hash TEXT    NOT NULL,
                created_at    TEXT    DEFAULT (datetime('now'))
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS favourites (
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                ticker  TEXT    NOT NULL,
                PRIMARY KEY (user_id, ticker)
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                token      TEXT    PRIMARY KEY,
                user_id    INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                expires_at TEXT    NOT NULL
            )
        """)
        conn.commit()


def _hash_password(password: str, salt: str | None = None) -> tuple[str, str]:
    if salt is None:
        salt = secrets.token_hex(16)
    key = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), 260_000)
    return key.hex(), salt


def _register_user(username: str, password: str) -> str | None:
    """Returns None on success, or an error message string on failure."""
    username = username.strip()
    if len(username) < 3:
        return "Username must be at least 3 characters."
    if len(password) < 6:
        return "Password must be at least 6 characters."
    pw_hash, salt = _hash_password(password)
    try:
        with _db_conn() as conn:
            conn.execute(
                "INSERT INTO users (username, password_hash) VALUES (?, ?)",
                (username, f"{salt}:{pw_hash}"),
            )
            conn.commit()
    except sqlite3.IntegrityError:
        return "That username is already taken."
    return None


def _login_user(username: str, password: str) -> tuple[int | None, str | None]:
    """Returns (user_id, None) on success, or (None, error_message) on failure."""
    with _db_conn() as conn:
        row = conn.execute(
            "SELECT id, password_hash FROM users WHERE username = ? COLLATE NOCASE",
            (username.strip(),),
        ).fetchone()
    if row is None:
        return None, "Invalid username or password."
    salt, stored_hash = row["password_hash"].split(":", 1)
    candidate_hash, _ = _hash_password(password, salt)
    if not secrets.compare_digest(candidate_hash, stored_hash):
        return None, "Invalid username or password."
    return row["id"], None


def _load_favourites(user_id: int) -> set[str]:
    with _db_conn() as conn:
        rows = conn.execute(
            "SELECT ticker FROM favourites WHERE user_id = ?", (user_id,)
        ).fetchall()
    return {row["ticker"] for row in rows}


def _save_favourites(user_id: int, starred: set[str]) -> None:
    with _db_conn() as conn:
        existing = {
            row["ticker"]
            for row in conn.execute(
                "SELECT ticker FROM favourites WHERE user_id = ?", (user_id,)
            ).fetchall()
        }
        for ticker in starred - existing:
            conn.execute(
                "INSERT OR IGNORE INTO favourites (user_id, ticker) VALUES (?, ?)",
                (user_id, ticker),
            )
        for ticker in existing - starred:
            conn.execute(
                "DELETE FROM favourites WHERE user_id = ? AND ticker = ?",
                (user_id, ticker),
            )
        conn.commit()


def _create_remember_token(user_id: int) -> str:
    token = secrets.token_urlsafe(32)
    expires_at = (datetime.now(UTC).replace(tzinfo=None) + timedelta(days=30)).isoformat(sep=" ", timespec="seconds")
    with _db_conn() as conn:
        conn.execute(
            "INSERT INTO sessions (token, user_id, expires_at) VALUES (?, ?, ?)",
            (token, user_id, expires_at),
        )
        conn.commit()
    return token


def _validate_remember_token(token: str) -> int | None:
    """Returns user_id if token is valid and not expired, otherwise None."""
    with _db_conn() as conn:
        row = conn.execute(
            "SELECT user_id, expires_at FROM sessions WHERE token = ?", (token,)
        ).fetchone()
    if row is None:
        return None
    if datetime.fromisoformat(row["expires_at"]) < datetime.now(UTC).replace(tzinfo=None):
        _delete_remember_token(token)
        return None
    return row["user_id"]


def _delete_remember_token(token: str) -> None:
    with _db_conn() as conn:
        conn.execute("DELETE FROM sessions WHERE token = ?", (token,))
        conn.commit()


def _get_username_by_id(user_id: int) -> str | None:
    with _db_conn() as conn:
        row = conn.execute("SELECT username FROM users WHERE id = ?", (user_id,)).fetchone()
    return row["username"] if row else None


TIMEFRAME_OPTIONS: dict[str, dict] = {
    "1D":  {"fetch_days": 2,   "filter_days": 1,   "interval": "5m",  "axis_fmt": "%H:%M"},
    "1W":  {"fetch_days": 14,  "filter_days": 7,   "interval": "30m", "axis_fmt": "%b %d %H:%M"},
    "1M":  {"fetch_days": 40,  "filter_days": 30,  "interval": "60m", "axis_fmt": "%b %d"},
    "3M":  {"fetch_days": 100, "filter_days": 90,  "interval": "1d",  "axis_fmt": "%b %d"},
    "6M":  {"fetch_days": 190, "filter_days": 180, "interval": "1d",  "axis_fmt": "%b %d"},
    "1Y":  {"fetch_days": 380, "filter_days": 365, "interval": "1d",  "axis_fmt": "%b %Y"},
}
SEC_USER_AGENT = os.getenv("SEC_USER_AGENT", "stock-signal-app contact@example.com")
RELIABLE_NEWS_SOURCES = {
    "reuters",
    "associated press",
    "ap news",
    "bloomberg",
    "cnbc",
    "marketwatch",
    "wall street journal",
    "financial times",
    "barron's",
    "investopedia",
    "morningstar",
    "seeking alpha",
    "the motley fool",
    "yahoo finance",
    "nasdaq",
    "federal reserve",
    "sec",
    "u.s. securities and exchange commission",
}


def is_reliable_source(domain: str) -> bool:
    normalized = domain.lower()
    return any(source in normalized for source in RELIABLE_NEWS_SOURCES)


@dataclass(frozen=True)
class SignalResult:
    ticker: str
    company: str
    sector: str
    score: int
    verdict: str
    holding_window: str
    risk: str
    price: float | None
    target_price: float | None
    market_summary: str
    news_summary: str
    news_sentiment: float
    news_highlights: list[str]
    social_summary: str
    social_sentiment: float
    social_highlights: list[str]
    policy_summary: str
    policy_sentiment: float
    policy_highlights: list[str]
    peer_summary: str
    evidence: list[str]
    source_links: list[str]


def compound_sentiment(texts: Iterable[str]) -> float:
    analyzer = SentimentIntensityAnalyzer()
    values = [analyzer.polarity_scores(text)["compound"] for text in texts if text]
    return float(np.mean(values)) if values else 0.0


@cache_data(ttl=900, show_spinner=False)
def get_market_data(ticker: str) -> tuple[pd.DataFrame, dict]:
    return get_yahoo_chart_data(ticker)


@cache_data(ttl=900, show_spinner=False)
def get_yahoo_chart_data(ticker: str) -> tuple[pd.DataFrame, dict]:
    end = datetime.now(UTC)
    start = end - timedelta(days=210)
    url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/{quote_plus(ticker.upper())}"
        f"?period1={int(start.timestamp())}&period2={int(end.timestamp())}"
        "&interval=1d&events=history"
    )
    result = None
    for attempt in range(3):
        try:
            response = requests.get(url, timeout=12, headers={"User-Agent": "Mozilla/5.0"})
            response.raise_for_status()
            result = response.json()["chart"]["result"][0]
            break
        except Exception:
            if attempt == 2:
                return pd.DataFrame(), {}
            time.sleep(0.7 * (attempt + 1))

    if result is None:
        return pd.DataFrame(), {}

    timestamps = result.get("timestamp") or []
    quote = (result.get("indicators", {}).get("quote") or [{}])[0]
    if not timestamps or not quote:
        return pd.DataFrame(), {}

    history = pd.DataFrame(
        {
            "Date": pd.to_datetime(timestamps, unit="s", utc=True).tz_convert(None),
            "Open": quote.get("open", []),
            "High": quote.get("high", []),
            "Low": quote.get("low", []),
            "Close": quote.get("close", []),
            "Volume": quote.get("volume", []),
        }
    )
    history = history.dropna(subset=["Close"]).set_index("Date").sort_index().tail(130)
    meta = result.get("meta", {})
    info = {
        "longName": meta.get("longName"),
        "shortName": meta.get("shortName"),
        "currentPrice": meta.get("regularMarketPrice"),
        "fiftyTwoWeekHigh": meta.get("fiftyTwoWeekHigh"),
        "fiftyTwoWeekLow": meta.get("fiftyTwoWeekLow"),
    }
    return history, {key: value for key, value in info.items() if value is not None}


def get_yahoo_chart_history(ticker: str) -> pd.DataFrame:
    history, _ = get_yahoo_chart_data(ticker)
    return history


@cache_data(ttl=900, show_spinner=False)
def get_chart_data(ticker: str, timeframe: str = "1W") -> tuple[pd.DataFrame, str]:
    cfg = TIMEFRAME_OPTIONS.get(timeframe, TIMEFRAME_OPTIONS["1W"])
    end = datetime.now(UTC)
    start = end - timedelta(days=cfg["fetch_days"])
    url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/{quote_plus(ticker.upper())}"
        f"?period1={int(start.timestamp())}&period2={int(end.timestamp())}"
        f"&interval={cfg['interval']}&events=history"
    )
    result = None
    for attempt in range(3):
        try:
            response = requests.get(url, timeout=12, headers={"User-Agent": "Mozilla/5.0"})
            response.raise_for_status()
            result = response.json()["chart"]["result"][0]
            break
        except Exception:
            if attempt == 2:
                return pd.DataFrame(), ticker.upper()
            time.sleep(0.7 * (attempt + 1))

    if result is None:
        return pd.DataFrame(), ticker.upper()

    timestamps = result.get("timestamp") or []
    quote = (result.get("indicators", {}).get("quote") or [{}])[0]
    if not timestamps or not quote:
        return pd.DataFrame(), ticker.upper()

    history = pd.DataFrame(
        {
            "Date": pd.to_datetime(timestamps, unit="s", utc=True).tz_convert(None),
            "Close": quote.get("close", []),
        }
    )
    history = history.dropna(subset=["Close"]).set_index("Date").sort_index()
    cutoff = pd.Timestamp(datetime.now()) - pd.Timedelta(days=cfg["filter_days"])
    history = history[history.index >= cutoff]

    meta = result.get("meta", {})
    label = meta.get("longName") or meta.get("shortName") or ticker.upper()
    return history, label


@cache_data(ttl=1800, show_spinner=False)
def gdelt_articles(query: str, max_records: int = 12) -> list[dict]:
    url = (
        "https://api.gdeltproject.org/api/v2/doc/doc"
        f"?query={quote_plus(query)}&mode=artlist&format=json&maxrecords={max_records}&sort=hybridrel"
    )
    try:
        response = requests.get(url, timeout=12)
        response.raise_for_status()
        return response.json().get("articles", [])
    except Exception:
        return []


@cache_data(ttl=1800, show_spinner=False)
def google_news_articles(query: str, max_records: int = 15) -> list[dict]:
    url = (
        "https://news.google.com/rss/search"
        f"?q={quote_plus(query)}&hl=en-US&gl=US&ceid=US:en"
    )
    try:
        response = requests.get(url, timeout=12, headers={"User-Agent": "Mozilla/5.0"})
        response.raise_for_status()
        root = ET.fromstring(response.text)
    except Exception:
        return []

    articles = []
    for item in root.findall("./channel/item")[:max_records]:
        source_node = item.find("{*}source")
        source = source_node.text if source_node is not None and source_node.text else ""
        title_node = item.find("title")
        link_node = item.find("link")
        title = title_node.text if title_node is not None and title_node.text else "Untitled"
        articles.append(
            {
                "title": title,
                "domain": source or "Google News",
                "url": link_node.text if link_node is not None and link_node.text else "",
                "source": source,
            }
        )
    return articles


def combined_news_articles(query: str, max_records: int = 15) -> list[dict]:
    articles = google_news_articles(query, max_records=max_records)
    if len(articles) < 4:
        articles.extend(gdelt_articles(query, max_records=max_records))

    seen = set()
    unique = []
    for article in articles:
        key = (article.get("title", "").strip().lower(), article.get("domain", "").strip().lower())
        if key in seen or not key[0]:
            continue
        seen.add(key)
        unique.append(article)
    unique.sort(key=lambda article: is_reliable_source(article.get("domain", "")), reverse=True)
    return unique[:max_records]


@cache_data(ttl=86400, show_spinner=False)
def sec_ticker_map() -> dict[str, dict]:
    url = "https://www.sec.gov/files/company_tickers_exchange.json"
    try:
        response = requests.get(url, timeout=12, headers={"User-Agent": SEC_USER_AGENT})
        response.raise_for_status()
        payload = response.json()
    except Exception:
        return {}

    fields = payload.get("fields", [])
    ticker_index = fields.index("ticker")
    cik_index = fields.index("cik")
    name_index = fields.index("name")
    exchange_index = fields.index("exchange")
    return {
        row[ticker_index].upper(): {
            "cik": int(row[cik_index]),
            "name": row[name_index],
            "exchange": row[exchange_index],
        }
        for row in payload.get("data", [])
    }


@cache_data(ttl=3600, show_spinner=False)
def sec_recent_filings(ticker: str, max_records: int = 5) -> list[dict]:
    company = sec_ticker_map().get(ticker.upper())
    if not company:
        return []

    cik = str(company["cik"]).zfill(10)
    url = f"https://data.sec.gov/submissions/CIK{cik}.json"
    try:
        response = requests.get(url, timeout=12, headers={"User-Agent": SEC_USER_AGENT})
        response.raise_for_status()
        recent = response.json().get("filings", {}).get("recent", {})
    except Exception:
        return []

    forms = recent.get("form", [])
    dates = recent.get("filingDate", [])
    accession_numbers = recent.get("accessionNumber", [])
    primary_docs = recent.get("primaryDocument", [])

    filings = []
    for form, filing_date, accession, primary_doc in zip(forms, dates, accession_numbers, primary_docs):
        if form not in {"10-K", "10-Q", "8-K", "20-F", "6-K", "DEF 14A"}:
            continue
        accession_path = accession.replace("-", "")
        filing_url = f"https://www.sec.gov/Archives/edgar/data/{company['cik']}/{accession_path}/{primary_doc}"
        filings.append(
            {
                "title": f"{company['name']} filed {form} on {filing_date}",
                "domain": "SEC EDGAR",
                "url": filing_url,
                "source": "SEC EDGAR",
            }
        )
        if len(filings) >= max_records:
            break
    return filings


@cache_data(ttl=1800, show_spinner=False)
def reddit_posts(ticker: str, company: str, limit: int = 15) -> list[str]:
    if praw is None:
        return []

    client_id = os.getenv("REDDIT_CLIENT_ID")
    client_secret = os.getenv("REDDIT_CLIENT_SECRET")
    user_agent = os.getenv("REDDIT_USER_AGENT", "stock-signal-app/1.0")
    if not client_id or not client_secret:
        return []

    try:
        reddit = praw.Reddit(
            client_id=client_id,
            client_secret=client_secret,
            user_agent=user_agent,
        )
        query = f"{ticker} OR {company}"
        posts = reddit.subreddit("stocks+investing+wallstreetbets").search(
            query,
            limit=limit,
            sort="new",
            time_filter="week",
        )
        return [f"{post.title}. {post.selftext[:240]}" for post in posts]
    except Exception:
        return []


@cache_data(ttl=900, show_spinner=False)
def stocktwits_posts(ticker: str, limit: int = 15) -> list[dict]:
    url = f"https://api.stocktwits.com/api/2/streams/symbol/{quote_plus(ticker.upper())}.json"
    try:
        response = requests.get(url, timeout=12, headers={"User-Agent": "Mozilla/5.0"})
        response.raise_for_status()
        messages = response.json().get("messages", [])
    except Exception:
        return []

    posts = []
    for message in messages[:limit]:
        body = message.get("body", "")
        user = (message.get("user") or {}).get("username", "Stocktwits")
        posts.append(
            {
                "title": body,
                "domain": f"Stocktwits/{user}",
                "url": f"https://stocktwits.com/message/{message.get('id')}",
            }
        )
    return posts


@cache_data(ttl=900, show_spinner=False)
def public_reddit_posts(ticker: str, company: str, limit: int = 10) -> list[dict]:
    query = ticker.upper()
    subreddits = "stocks+investing+wallstreetbets+SecurityAnalysis+ValueInvesting"
    url = (
        f"https://www.reddit.com/r/{subreddits}/search.json"
        f"?q={quote_plus(query)}&restrict_sr=1&sort=new&t=week&limit={limit}"
    )
    try:
        response = requests.get(url, timeout=12, headers={"User-Agent": "stock-signal-app/1.0"})
        response.raise_for_status()
        children = response.json().get("data", {}).get("children", [])
    except Exception:
        return []

    posts = []
    for child in children:
        data = child.get("data", {})
        title = data.get("title", "")
        selftext = data.get("selftext", "")[:200]
        searchable = f"{title} {selftext}".lower()
        company_terms = [term.lower() for term in company.replace(",", "").split() if len(term) > 4]
        if ticker.lower() not in searchable and not any(term in searchable for term in company_terms[:2]):
            continue
        subreddit = data.get("subreddit", "reddit")
        permalink = data.get("permalink", "")
        posts.append(
            {
                "title": f"{title}. {selftext}",
                "domain": f"r/{subreddit}",
                "url": f"https://www.reddit.com{permalink}" if permalink else "",
            }
        )
    return posts


def social_posts(ticker: str, company: str) -> list[dict]:
    posts = stocktwits_posts(ticker)
    posts.extend(public_reddit_posts(ticker, company))
    if not posts:
        posts.extend({"title": text, "domain": "Reddit API", "url": ""} for text in reddit_posts(ticker, company))
    return posts[:20]


def summarize_articles(articles: list[dict], label: str = "coverage") -> tuple[float, str, list[str]]:
    titles = [article.get("title", "") for article in articles]
    sentiment = compound_sentiment(titles)
    if not articles:
        return 0.0, "No recent coverage found from the current source mix.", []

    top_titles = [article.get("title", "Untitled") for article in articles[:3]]
    domains = []
    for article in articles:
        domain = article.get("domain", "")
        if domain and domain not in domains:
            domains.append(domain)
    reliable_hits = [domain for domain in domains if is_reliable_source(domain)]
    reliability = (
        f"reliable-source hits include {', '.join(reliable_hits[:3])}"
        if reliable_hits
        else "source reliability varies; review linked items before acting"
    )
    summary = (
        f"{len(articles)} recent {label} items found; sentiment {sentiment:+.2f}; "
        f"sources include {', '.join(domains[:4]) or 'mixed outlets'}; {reliability}."
    )
    return sentiment, summary, top_titles


_THEME_KEYWORDS: dict[str, set[str]] = {
    "earnings / revenue": {"earnings", "revenue", "profit", "eps", "quarterly", "results", "income", "sales"},
    "forward guidance": {"guidance", "forecast", "outlook", "raised", "lowered", "estimates", "projects"},
    "legal / regulatory": {"lawsuit", "antitrust", "probe", "investigation", "fine", "penalty", "sec", "ftc", "doj", "regulation", "compliance"},
    "M&A / deals": {"acquisition", "merger", "acquire", "takeover", "deal", "buyout", "partnership", "joint venture"},
    "analyst activity": {"upgrade", "downgrade", "target", "analyst", "rating", "overweight", "underweight", "buy rating", "sell rating"},
    "product / innovation": {"product", "launch", "release", "new model", "ai", "chip", "patent", "innovation", "technology"},
    "macro / market": {"interest rate", "inflation", "recession", "federal reserve", "fed", "gdp", "tariff", "sanctions"},
    "leadership / restructuring": {"ceo", "cfo", "executive", "layoff", "restructur", "resign", "appoint"},
}


def _coverage_narrative(sentiment: float, highlights: list[str], label: str = "coverage") -> str:
    if not highlights:
        return f"No recent {label} found."

    combined = " ".join(highlights).lower()
    themes = [name for name, kws in _THEME_KEYWORDS.items() if any(k in combined for k in kws)]

    if themes:
        if len(themes) == 1:
            topic_line = f"Recent {label} is focused on **{themes[0]}**."
        elif len(themes) == 2:
            topic_line = f"Recent {label} covers **{themes[0]}** and **{themes[1]}**."
        else:
            topic_line = f"Recent {label} spans **{', '.join(themes[:-1])}**, and **{themes[-1]}**."
    else:
        topic_line = f"Recent {label} does not centre on a single clear theme."

    if sentiment > 0.25:
        tone = "broadly positive"
        impact = "Positive coverage is acting as a near-term tailwind — it attracts buying interest and supports bullish price setups."
        fwd = "If the positive tone is backed by a fundamental catalyst (earnings beat, guidance raise, or analyst upgrade), momentum can sustain a multi-week upward move. Monitor for follow-through volume."
    elif sentiment > 0.05:
        tone = "mildly positive"
        impact = "Coverage leans constructive but has not produced a strong single catalyst, so the lift to the stock is limited."
        fwd = "A volume-backed price move above a key resistance level would confirm the soft positive tone. Sentiment alone is unlikely to drive a breakout."
    elif sentiment < -0.25:
        tone = "notably negative"
        impact = "Negative coverage is creating a near-term headwind — it suppresses buying demand and can prompt institutional selling or stop-loss triggers."
        fwd = "Expect elevated volatility. The stock may stabilise once the negative issue is fully priced in, but additional negative developments could accelerate the decline. Size positions accordingly."
    elif sentiment < -0.05:
        tone = "mildly negative"
        impact = "Coverage tilts cautious, which may limit upside and keep buyers on the sidelines, though it is not a critical red flag on its own."
        fwd = "Watch whether the cautious narrative escalates or resolves — either outcome can move the stock significantly from current levels."
    else:
        tone = "neutral / mixed"
        impact = "There is no strong directional signal from this coverage; bullish and bearish items roughly cancel out."
        fwd = "Near-term price direction will likely be determined by technical levels, upcoming earnings, or macro conditions rather than the news tone itself."

    return (
        f"{topic_line}  \n\n"
        f"**Tone:** {tone} (sentiment score {sentiment:+.2f})  \n"
        f"**Effect on stock now:** {impact}  \n"
        f"**Outlook going forward:** {fwd}"
    )


def market_signals(history: pd.DataFrame, info: dict) -> tuple[float, str, str, list[str]]:
    if history.empty or len(history) < 60:
        return 0.0, "Insufficient price history.", "High", ["Price history was unavailable or too short."]

    close = history["Close"]
    volume = history["Volume"]
    last = float(close.iloc[-1])
    sma20 = float(close.rolling(20).mean().iloc[-1])
    sma50 = float(close.rolling(50).mean().iloc[-1])
    high_3m = float(close.tail(63).max())
    low_3m = float(close.tail(63).min())
    return_1m = float(close.pct_change(21).iloc[-1])
    return_3m = float(close.pct_change(63).iloc[-1])
    volatility = float(close.pct_change().tail(63).std() * np.sqrt(252))
    volume_ratio = float(volume.tail(5).mean() / max(volume.tail(60).mean(), 1))
    target_price = info.get("targetMeanPrice")

    score = 0.0
    evidence = []

    if last > sma20 > sma50:
        score += 18
        evidence.append("Price is above 20-day and 50-day moving averages.")
    elif last > sma50:
        score += 8
        evidence.append("Price is above its 50-day moving average.")
    else:
        score -= 10
        evidence.append("Price trend is weak versus moving averages.")

    if return_1m > 0.08:
        score += 10
        evidence.append(f"One-month momentum is strong at {return_1m:.1%}.")
    elif return_1m < -0.08:
        score -= 10
        evidence.append(f"One-month momentum is weak at {return_1m:.1%}.")

    if return_3m > 0.12:
        score += 8
    elif return_3m < -0.12:
        score -= 8

    if volume_ratio > 1.25 and return_1m > 0:
        score += 7
        evidence.append("Recent volume is elevated while price momentum is positive.")

    if isinstance(target_price, (int, float)) and target_price > 0:
        upside = (float(target_price) - last) / last
        if upside > 0.15:
            score += 10
            evidence.append(f"Analyst mean target implies about {upside:.0%} upside.")
        elif upside < -0.05:
            score -= 8
            evidence.append(f"Analyst mean target is below current price by about {-upside:.0%}.")

    if volatility > 0.55:
        score -= 8
        risk = "High"
    elif volatility > 0.32:
        score -= 3
        risk = "Medium"
    else:
        risk = "Lower"

    location = (last - low_3m) / max(high_3m - low_3m, 0.01)
    if location > 0.9 and return_1m > 0.18:
        score -= 5
        evidence.append("Price is near a three-month high after a fast move, so pullback risk is higher.")

    summary = (
        f"Last ${last:.2f}; 1M {return_1m:.1%}; 3M {return_3m:.1%}; "
        f"annualized volatility {volatility:.1%}; volume ratio {volume_ratio:.2f}x."
    )
    return score, summary, risk, evidence


def holding_window(score: int, risk: str, policy_sentiment: float) -> str:
    if score >= 78 and risk != "High" and policy_sentiment > -0.15:
        return "3-12 months, reassess after earnings or a 12-15% drawdown."
    if score >= 65:
        return "4-12 weeks, reassess weekly and around major news."
    if score >= 55:
        return "1-4 weeks only if your own research confirms the setup."
    return "No buy window suggested right now."


def verdict(score: int) -> str:
    if score >= 70:
        return "Buy candidate"
    if score >= 55:
        return "Watch closely"
    return "Avoid for now"


def _peer_tickers(ticker: str) -> list[str]:
    cats = [cat for cat, members in STOCK_CATEGORIES.items() if ticker.upper() in members]
    peers: list[str] = []
    for cat in cats:
        for t in STOCK_CATEGORIES[cat]:
            if t != ticker.upper() and t not in peers:
                peers.append(t)
    return peers[:8]


@cache_data(ttl=900, show_spinner=False)
def _peer_analysis(ticker: str) -> tuple[str, float, float]:
    """Return (summary, avg_peer_1m_return, peer_score_adj) for the ticker's sector peers."""
    peers = _peer_tickers(ticker)
    if not peers:
        return "Ticker not mapped to a known category — no peer comparison available.", 0.0, 0.0

    main_hist, _ = get_yahoo_chart_data(ticker)
    main_ret: float | None = None
    if not main_hist.empty and len(main_hist) >= 22:
        main_ret = float(main_hist["Close"].pct_change(21).iloc[-1])

    peer_data: list[tuple[str, float]] = []
    for peer in peers[:6]:
        try:
            hist, _ = get_yahoo_chart_data(peer)
            if not hist.empty and len(hist) >= 22:
                peer_data.append((peer, float(hist["Close"].pct_change(21).iloc[-1])))
        except Exception:
            pass

    if not peer_data:
        return "Peer return data unavailable.", 0.0, 0.0

    avg_peer = float(np.mean([r for _, r in peer_data]))
    ranked = sorted(peer_data, key=lambda x: x[1], reverse=True)
    peer_lines = ", ".join(f"{p} {r:+.1%}" for p, r in ranked)

    if main_ret is not None:
        diff = main_ret - avg_peer
        if diff > 0.05:
            rel = f"outperforming peers by {diff:+.1%}"
        elif diff < -0.05:
            rel = f"underperforming peers by {abs(diff):.1%}"
        else:
            rel = "roughly in line with peers"
        summary = (
            f"1-month peer returns — {peer_lines}. "
            f"Sector avg: {avg_peer:+.1%}. "
            f"{ticker.upper()} ({main_ret:+.1%}) is {rel}."
        )
    else:
        summary = f"1-month peer returns — {peer_lines}. Sector avg: {avg_peer:+.1%}."

    # Sector momentum bonus/penalty
    if avg_peer > 0.10:
        adj = 6.0
    elif avg_peer > 0.05:
        adj = 3.0
    elif avg_peer < -0.10:
        adj = -6.0
    elif avg_peer < -0.05:
        adj = -3.0
    else:
        adj = 0.0

    return summary, avg_peer, adj


def analyze_ticker(ticker: str) -> SignalResult:
    history, info = get_market_data(ticker)
    company = info.get("longName") or info.get("shortName") or ticker.upper()
    sector = info.get("sector") or "Unknown sector"
    price = info.get("currentPrice") or (float(history["Close"].iloc[-1]) if not history.empty else None)
    target_price = info.get("targetMeanPrice")

    market_score, market_summary, risk, market_evidence = market_signals(history, info)

    sec_filings = sec_recent_filings(ticker)
    news_articles = combined_news_articles(f'{ticker} stock OR "{company}" earnings revenue guidance', max_records=15)
    news_articles = [*sec_filings, *news_articles]
    news_sentiment, news_summary, news_titles = summarize_articles(news_articles, label="news")

    policy_terms = " OR ".join(f'"{term}"' for term in POLICY_TERMS)
    policy_target = sector if sector != "Unknown sector" else company
    policy_query = f'"{company}" ({policy_terms})'
    policy_articles = combined_news_articles(policy_query, max_records=12)
    if len(policy_articles) < 4 and policy_target != company:
        policy_articles.extend(combined_news_articles(f'"{policy_target}" ({policy_terms})', max_records=8))
        policy_articles.sort(key=lambda article: is_reliable_source(article.get("domain", "")), reverse=True)
    policy_sentiment, policy_summary, policy_titles = summarize_articles(policy_articles, label="policy/regulatory")

    posts = social_posts(ticker, company)
    social_sentiment = compound_sentiment([post.get("title", "") for post in posts])
    social_domains = sorted({post.get("domain", "") for post in posts if post.get("domain")})
    social_summary = (
        f"{len(posts)} recent public social posts found; sentiment {social_sentiment:+.2f}; "
        f"sources include {', '.join(social_domains[:4])}. Treat social posts as unverified market chatter."
        if posts
        else "No recent public Stocktwits/Reddit posts found; configure Reddit API keys for deeper coverage."
    )

    peer_summary, avg_peer_ret, peer_adj = _peer_analysis(ticker)

    raw_score = 50 + market_score + (news_sentiment * 16) + (social_sentiment * 10) + (policy_sentiment * 12) + peer_adj
    final_score = int(np.clip(round(raw_score), 0, 100))

    if policy_sentiment < -0.25:
        market_evidence.append("Political/regulatory coverage is notably negative, reducing conviction.")
    if news_sentiment > 0.25:
        market_evidence.append("Recent news sentiment is positive.")
    elif news_sentiment < -0.25:
        market_evidence.append("Recent news sentiment is negative.")

    # Peer relative performance evidence
    if not history.empty and len(history) >= 22:
        main_1m = float(history["Close"].pct_change(21).iloc[-1])
        diff = main_1m - avg_peer_ret
        if diff > 0.08:
            market_evidence.append(f"Significantly outperforming sector peers by {diff:+.1%} over 1 month.")
        elif diff < -0.08:
            market_evidence.append(f"Significantly underperforming sector peers by {abs(diff):.1%} over 1 month.")
    if avg_peer_ret > 0.08:
        market_evidence.append(f"Sector momentum is strong — peer avg 1M return {avg_peer_ret:+.1%}.")
    elif avg_peer_ret < -0.08:
        market_evidence.append(f"Sector momentum is weak — peer avg 1M return {avg_peer_ret:+.1%}.")

    evidence = market_evidence + news_titles[:2] + policy_titles[:2]

    def _fmt_article(a: dict) -> str:
        t = a.get("title", "").replace("\n", " ").strip()[:120]
        url = a.get("url", "")
        dom = a.get("domain", "")
        suffix = f" — *{dom}*" if dom else ""
        return f"[{t}]({url}){suffix}" if url else f"{t}{suffix}"

    news_highlights = [_fmt_article(a) for a in news_articles[:6] if a.get("title")]
    policy_highlights = [_fmt_article(a) for a in policy_articles[:5] if a.get("title")]
    social_highlights = [
        f"*{p.get('domain', 'Social')}:* {p.get('title', '').strip()[:150]}"
        for p in posts[:5] if p.get("title")
    ]

    source_links = []
    for article in [*news_articles[:4], *policy_articles[:3], *posts[:3]]:
        title = article.get("title", "Source").replace("\n", " ").strip()
        url = article.get("url", "")
        domain = article.get("domain", "source")
        if url:
            source_links.append(f"[{domain}: {title[:90]}]({url})")
        else:
            source_links.append(f"{domain}: {title[:90]}")

    return SignalResult(
        ticker=ticker.upper(),
        company=company,
        sector=sector,
        score=final_score,
        verdict=verdict(final_score),
        holding_window=holding_window(final_score, risk, policy_sentiment),
        risk=risk,
        price=float(price) if isinstance(price, (int, float)) else None,
        target_price=float(target_price) if isinstance(target_price, (int, float)) else None,
        market_summary=market_summary,
        news_summary=news_summary,
        news_sentiment=float(news_sentiment),
        news_highlights=news_highlights,
        social_summary=social_summary,
        social_sentiment=float(social_sentiment),
        social_highlights=social_highlights,
        policy_summary=policy_summary,
        policy_sentiment=float(policy_sentiment),
        policy_highlights=policy_highlights,
        peer_summary=peer_summary,
        evidence=evidence[:8],
        source_links=source_links[:10],
    )


def _alert_candidates(results: list[SignalResult], minimum_score: int) -> list[SignalResult]:
    return [r for r in results if r.score >= minimum_score][:5]


def _sell_levels(result: SignalResult) -> dict:
    if not result.price:
        return {}
    price = result.price
    stop_pct = {"High": 0.08, "Medium": 0.10, "Lower": 0.12}.get(result.risk, 0.10)
    stop_loss = round(price * (1 - stop_pct), 2)
    if result.target_price and result.target_price > price:
        take_profit = round(result.target_price, 2)
        tp_source = "analyst target"
    elif result.score >= 70:
        take_profit = round(price * 1.15, 2)
        tp_source = "+15% from entry"
    else:
        take_profit = round(price * 1.10, 2)
        tp_source = "+10% from entry"
    return {
        "stop_loss": stop_loss,
        "stop_pct": stop_pct,
        "take_profit": take_profit,
        "tp_source": tp_source,
    }


def _format_candidate_text(result: SignalResult) -> str:
    lvl = _sell_levels(result)
    lines = [
        "=" * 52,
        f"{result.ticker}  —  {result.company}",
        f"Score: {result.score}/100   Verdict: {result.verdict}   Risk: {result.risk}",
        "",
    ]
    if result.price:
        lines.append(f"Current price : ${result.price:,.2f}")
    if lvl:
        lines.append(f"Take profit   : ${lvl['take_profit']:,.2f}  ({lvl['tp_source']})")
        lines.append(f"Stop loss     : ${lvl['stop_loss']:,.2f}  (-{lvl['stop_pct']:.0%})  — exit if price falls here")
    lines += [
        "",
        f"Holding window: {result.holding_window}",
        "",
        "Why this signal:",
    ]
    for point in result.evidence:
        lines.append(f"  • {point}")
    lines += [
        "",
        f"Market  : {result.market_summary}",
        f"News    : {result.news_summary}",
        f"Social  : {result.social_summary}",
        f"Peers   : {result.peer_summary}",
        "",
        "When to sell:",
    ]
    if lvl:
        lines.append(f"  • TAKE PROFIT  — sell above ${lvl['take_profit']:,.2f} ({lvl['tp_source']})")
        lines.append(f"  • STOP LOSS    — exit below ${lvl['stop_loss']:,.2f} to limit downside to ~{lvl['stop_pct']:.0%}")
    lines += [
        "  • HOLDING LIMIT — do not hold beyond: " + result.holding_window,
        "  • RESCAN        — if the score drops below 55 on the next run, exit the position.",
    ]
    return "\n".join(lines)


def _format_candidate_html(result: SignalResult, cid: str | None = None) -> str:
    lvl = _sell_levels(result)
    verdict_color = {"Buy candidate": "#2ca02c", "Watch closely": "#ff7f0e"}.get(result.verdict, "#d62728")
    risk_color = {"High": "#d62728", "Medium": "#ff7f0e", "Lower": "#2ca02c"}.get(result.risk, "#888")
    price_row = f"<tr><td><b>Price</b></td><td>${result.price:,.2f}</td></tr>" if result.price else ""
    tp_row = (
        f"<tr><td><b>Take profit</b></td><td style='color:#2ca02c'><b>${lvl['take_profit']:,.2f}</b> ({lvl['tp_source']})</td></tr>"
        if lvl else ""
    )
    sl_row = (
        f"<tr><td><b>Stop loss</b></td><td style='color:#d62728'><b>${lvl['stop_loss']:,.2f}</b>"
        f" (–{lvl['stop_pct']:.0%}) — exit if price falls here</td></tr>"
        if lvl else ""
    )
    evidence_items = "".join(f"<li>{e}</li>" for e in result.evidence)
    sell_items = ""
    if lvl:
        sell_items += f"<li><b>TAKE PROFIT</b> — sell above <b>${lvl['take_profit']:,.2f}</b> ({lvl['tp_source']})</li>"
        sell_items += (
            f"<li><b>STOP LOSS</b> — exit below <b>${lvl['stop_loss']:,.2f}</b>"
            f" to cap downside at ~{lvl['stop_pct']:.0%}</li>"
        )
    sell_items += f"<li><b>HOLDING LIMIT</b> — {result.holding_window}</li>"
    sell_items += "<li><b>RESCAN</b> — if score drops below 55, consider exiting.</li>"
    chart_html = f'<img src="cid:{cid}" style="width:100%;max-width:640px;margin-top:10px"/>' if cid else ""
    return f"""
<div style="font-family:Arial,sans-serif;border:1px solid #ddd;border-radius:6px;
            padding:16px;margin-bottom:20px;background:#fafafa">
  <h2 style="margin:0 0 4px">{result.ticker}
    <span style="font-size:14px;color:{verdict_color};margin-left:8px">{result.verdict}</span>
  </h2>
  <p style="margin:0 0 12px;color:#555">{result.company} &nbsp;·&nbsp; {result.sector}</p>
  <table style="border-collapse:collapse;width:100%;margin-bottom:12px">
    <tr><td style="padding:3px 8px"><b>Score</b></td>
        <td style="padding:3px 8px"><b>{result.score}/100</b></td></tr>
    <tr><td style="padding:3px 8px"><b>Risk</b></td>
        <td style="padding:3px 8px;color:{risk_color}"><b>{result.risk}</b></td></tr>
    {price_row}{tp_row}{sl_row}
    <tr><td style="padding:3px 8px"><b>Hold&nbsp;window</b></td>
        <td style="padding:3px 8px">{result.holding_window}</td></tr>
  </table>
  <h3 style="margin:8px 0 4px">Why this signal</h3>
  <ul style="margin:0 0 12px;padding-left:20px">{evidence_items}</ul>
  <p style="font-size:12px;color:#555"><b>Market:</b> {result.market_summary}</p>
  <p style="font-size:12px;color:#555"><b>News:</b> {result.news_summary}</p>
  <p style="font-size:12px;color:#555"><b>Peers:</b> {result.peer_summary}</p>
  <h3 style="margin:8px 0 4px;color:#c0392b">When to sell</h3>
  <ul style="margin:0 0 12px;padding-left:20px">{sell_items}</ul>
  {chart_html}
</div>"""


def _generate_chart_gif(result: SignalResult) -> bytes | None:
    if not _HAS_MATPLOTLIB:
        return None
    try:
        from matplotlib.animation import FuncAnimation, PillowWriter
    except ImportError:
        return _generate_chart_png(result)

    history, _ = get_market_data(result.ticker)
    if history.empty or len(history) < 5:
        return None

    lvl = _sell_levels(result)
    data = history["Close"].tail(45)
    sma = history["Close"].rolling(20).mean().tail(45)

    fig, ax = plt.subplots(figsize=(8, 3.5))
    all_vals = list(data.values)
    if lvl and result.price:
        all_vals += [lvl["stop_loss"], lvl["take_profit"]]
    y_pad = max((max(all_vals) - min(all_vals)) * 0.06, 0.5)
    ax.set_xlim(data.index[0], data.index[-1])
    ax.set_ylim(min(all_vals) - y_pad, max(all_vals) + y_pad)

    if lvl and result.price:
        ax.axhline(lvl["stop_loss"], color="#d62728", linewidth=1, linestyle=":", alpha=0.7)
        ax.axhline(lvl["take_profit"], color="#2ca02c", linewidth=1, linestyle=":", alpha=0.7)
        ax.text(data.index[0], lvl["stop_loss"], f" Stop ${lvl['stop_loss']:.2f}", color="#d62728", fontsize=7, va="bottom")
        ax.text(data.index[0], lvl["take_profit"], f" Target ${lvl['take_profit']:.2f}", color="#2ca02c", fontsize=7, va="bottom")

    (line,) = ax.plot([], [], color="#4c9be8", linewidth=1.8, label="Close")
    (sma_line,) = ax.plot([], [], color="#ff7f0e", linewidth=1.1, linestyle="--", alpha=0.85, label="SMA 20")

    ax.set_title(f"{result.ticker} — {result.company}  (last 45 days)", fontsize=11)
    ax.set_ylabel("Price ($)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
    plt.xticks(rotation=25, ha="right")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()

    dates = list(data.index)
    prices = list(data.values)
    sma_vals = list(sma.values)
    n = len(dates)
    step = max(1, n // 35)
    frames = list(range(0, n, step))
    if frames[-1] != n - 1:
        frames.append(n - 1)
    # Hold on the final frame for ~1 second at 8 fps
    frames += [n - 1] * 8

    def update(frame):
        end = max(2, frame + 1)
        line.set_data(dates[:end], prices[:end])
        valid = [(d, s) for d, s in zip(dates[:end], sma_vals[:end]) if not np.isnan(s)]
        if valid:
            sd, sv = zip(*valid)
            sma_line.set_data(list(sd), list(sv))
        return line, sma_line

    anim = FuncAnimation(fig, update, frames=frames, blit=True)
    buf = io.BytesIO()
    try:
        anim.save(buf, writer=PillowWriter(fps=8), dpi=85)
    except Exception:
        plt.close(fig)
        return _generate_chart_png(result)
    plt.close(fig)
    buf.seek(0)
    return buf.read()


def _generate_chart_png(result: SignalResult) -> bytes | None:
    if not _HAS_MATPLOTLIB:
        return None
    history, _ = get_market_data(result.ticker)
    if history.empty or len(history) < 5:
        return None

    lvl = _sell_levels(result)
    data = history.tail(30)
    sma = history["Close"].rolling(20).mean().tail(30)

    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.plot(data.index, data["Close"], color="#4c9be8", linewidth=1.8, label="Close")
    ax.plot(data.index, sma, color="#ff7f0e", linewidth=1.1, linestyle="--", label="SMA 20", alpha=0.85)
    if lvl and result.price:
        ax.axhline(lvl["stop_loss"], color="#d62728", linewidth=1, linestyle=":", label=f"Stop ${lvl['stop_loss']:.2f}")
        ax.axhline(lvl["take_profit"], color="#2ca02c", linewidth=1, linestyle=":", label=f"Target ${lvl['take_profit']:.2f}")
    ax.set_title(f"{result.ticker} — {result.company}  (last 30 days)", fontsize=11)
    ax.set_ylabel("Price ($)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=1))
    plt.xticks(rotation=25, ha="right")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110)
    plt.close(fig)
    buf.seek(0)
    return buf.read()


def send_email(
    results: list[SignalResult],
    minimum_score: int,
    *,
    email_from: str | None = None,
    email_password: str | None = None,
    email_to: str | None = None,
) -> str:
    ef = email_from or os.getenv("EMAIL_FROM")
    ep = email_password or os.getenv("EMAIL_APP_PASSWORD")
    et = email_to or os.getenv("EMAIL_TO")
    missing = [k for k, v in {"EMAIL_FROM": ef, "EMAIL_APP_PASSWORD": ep, "EMAIL_TO": et}.items() if not v]
    if missing:
        return f"Email not sent. Missing: {', '.join(missing)}"

    candidates = _alert_candidates(results, minimum_score)
    if not candidates:
        return "Email not sent. No candidates passed the alert threshold."

    outer = MIMEMultipart("related")
    outer["Subject"] = f"Stock Signal Alert — {len(candidates)} candidate(s)"
    outer["From"] = ef
    outer["To"] = et

    html_parts = [
        "<html><body style='font-family:Arial,sans-serif;max-width:700px;margin:auto'>",
        f"<h1>Stock Signal Alert — {len(candidates)} candidate(s)</h1>",
        f"<p style='color:#888'>{datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')}</p>",
    ]
    for i, r in enumerate(candidates):
        gif = _generate_chart_gif(r)
        cid = f"chart_{r.ticker}_{i}"
        html_parts.append(_format_candidate_html(r, cid=cid if gif else None))
        if gif:
            img = MIMEImage(gif, _subtype="gif", name=f"{r.ticker}.gif")
            img.add_header("Content-ID", f"<{cid}>")
            img.add_header("Content-Disposition", "inline", filename=f"{r.ticker}.gif")
            outer.attach(img)
    html_parts.append("</body></html>")

    alt_part = MIMEMultipart("alternative")
    plain = "\n\n".join(_format_candidate_text(r) for r in candidates)
    alt_part.attach(MIMEText(plain, "plain"))
    alt_part.attach(MIMEText("".join(html_parts), "html"))
    outer.attach(alt_part)

    try:
        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
            server.login(ef, ep)
            server.send_message(outer)
        return f"Email sent with {len(candidates)} candidate(s)."
    except Exception as exc:
        return f"Email failed: {exc}"


def send_telegram(
    results: list[SignalResult],
    minimum_score: int,
    *,
    bot_token: str | None = None,
    chat_id: str | None = None,
) -> str:
    bt = bot_token or os.getenv("TELEGRAM_BOT_TOKEN")
    ci = chat_id or os.getenv("TELEGRAM_CHAT_ID")
    missing = [k for k, v in {"TELEGRAM_BOT_TOKEN": bt, "TELEGRAM_CHAT_ID": ci}.items() if not v]
    if missing:
        return f"Telegram not sent. Missing: {', '.join(missing)}"

    candidates = _alert_candidates(results, minimum_score)
    if not candidates:
        return "Telegram not sent. No candidates passed the alert threshold."

    bot_token = bt
    chat_id = ci
    errors: list[str] = []

    for r in candidates:
        text = _format_candidate_text(r)
        gif = _generate_chart_gif(r)

        if gif:
            try:
                caption = text[:1024]
                requests.post(
                    f"https://api.telegram.org/bot{bot_token}/sendAnimation",
                    data={"chat_id": chat_id, "caption": caption, "parse_mode": ""},
                    files={"animation": (f"{r.ticker}.gif", gif, "image/gif")},
                    timeout=30,
                ).raise_for_status()
            except Exception as exc:
                errors.append(f"{r.ticker} animation: {exc}")
            if len(text) > 1024:
                try:
                    requests.post(
                        f"https://api.telegram.org/bot{bot_token}/sendMessage",
                        json={"chat_id": chat_id, "text": text[:4096]},
                        timeout=10,
                    ).raise_for_status()
                except Exception as exc:
                    errors.append(f"{r.ticker} text: {exc}")
        else:
            try:
                requests.post(
                    f"https://api.telegram.org/bot{bot_token}/sendMessage",
                    json={"chat_id": chat_id, "text": text[:4096]},
                    timeout=10,
                ).raise_for_status()
            except Exception as exc:
                errors.append(f"{r.ticker}: {exc}")

    if errors:
        return f"Telegram partial failure: {'; '.join(errors)}"
    return f"Telegram sent {len(candidates)} candidate(s)."


def _discord_send_to_channel(channel_id: str, bot_token: str, text: str, gif: bytes | None, ticker: str) -> str | None:
    """Send one candidate message to a Discord channel. Returns error string or None on success."""
    auth = {"Authorization": f"Bot {bot_token}"}
    content = f"```\n{text[:1900]}\n```"
    try:
        if gif:
            requests.post(
                f"https://discord.com/api/v10/channels/{channel_id}/messages",
                headers=auth,
                data={"content": content},
                files={"file": (f"{ticker}.gif", gif, "image/gif")},
                timeout=30,
            ).raise_for_status()
        else:
            requests.post(
                f"https://discord.com/api/v10/channels/{channel_id}/messages",
                headers={**auth, "Content-Type": "application/json"},
                json={"content": content},
                timeout=10,
            ).raise_for_status()
    except Exception as exc:
        return str(exc)
    return None


def send_discord(
    results: list[SignalResult],
    minimum_score: int,
    *,
    bot_token: str | None = None,
    user_id: str | None = None,
    webhook_url: str | None = None,
) -> str:
    bt = bot_token or os.getenv("DISCORD_BOT_TOKEN")
    uid = user_id or os.getenv("DISCORD_USER_ID")
    wh = webhook_url or os.getenv("DISCORD_WEBHOOK_URL")

    candidates = _alert_candidates(results, minimum_score)
    if not candidates:
        return "Discord not sent. No candidates passed the alert threshold."

    # ── Bot DM (preferred) ───────────────────────────────────────────────────
    if bt and uid:
        try:
            resp = requests.post(
                "https://discord.com/api/v10/users/@me/channels",
                headers={"Authorization": f"Bot {bt}", "Content-Type": "application/json"},
                json={"recipient_id": str(uid)},
                timeout=10,
            )
            resp.raise_for_status()
            channel_id = resp.json()["id"]
        except Exception as exc:
            return (
                f"Discord DM failed — could not open DM channel: {exc}. "
                "Make sure the bot shares a server with the recipient and the recipient has DMs enabled."
            )
        errors = [
            e for r in candidates
            if (e := _discord_send_to_channel(channel_id, bt, _format_candidate_text(r), _generate_chart_gif(r), r.ticker))
        ]
        if errors:
            return f"Discord DM partial failure: {'; '.join(errors)}"
        return f"Discord DM sent {len(candidates)} candidate(s) to user {uid}."

    # ── Webhook fallback ─────────────────────────────────────────────────────
    if wh:
        errors: list[str] = []
        for r in candidates:
            text = _format_candidate_text(r)
            gif = _generate_chart_gif(r)
            content = f"```\n{text[:1900]}\n```"
            try:
                if gif:
                    requests.post(wh, data={"content": content},
                                  files={"file": (f"{r.ticker}.gif", gif, "image/gif")}, timeout=30).raise_for_status()
                else:
                    requests.post(wh, json={"content": content}, timeout=10).raise_for_status()
            except Exception as exc:
                errors.append(f"{r.ticker}: {exc}")
        if errors:
            return f"Discord webhook partial failure: {'; '.join(errors)}"
        return f"Discord webhook sent {len(candidates)} candidate(s)."

    return (
        "Discord not sent. Add DISCORD_BOT_TOKEN + DISCORD_USER_ID to .env "
        "(bot DM), or DISCORD_WEBHOOK_URL (channel webhook)."
    )


@cache_data(ttl=3600, show_spinner=False)
def _dynamic_tickers(tab_name: str, pool: tuple[str, ...], n: int) -> list[str]:
    """
    Rank tickers in *pool* by a simple momentum score and return the top *n*.
    For the Bearish Watch tab the ranking is inverted (worst performers first).
    Results are cached for 1 hour so the displayed stocks rotate automatically.
    """
    bearish = tab_name == "📉 Bearish Watch"
    scores: list[tuple[str, float]] = []
    for ticker in pool:
        try:
            hist, _ = get_yahoo_chart_data(ticker)
            if hist.empty or len(hist) < 6:
                scores.append((ticker, float("nan")))
                continue
            close = hist["Close"]
            last = float(close.iloc[-1])
            ret_1w = float(close.pct_change(5).iloc[-1]) if len(hist) >= 6 else 0.0
            ret_1m = float(close.pct_change(21).iloc[-1]) if len(hist) >= 22 else 0.0
            sma20 = float(close.rolling(20).mean().iloc[-1]) if len(hist) >= 20 else last
            trend = 1.0 if last > sma20 else -1.0
            score = ret_1m * 50.0 + ret_1w * 30.0 + trend * 20.0
            scores.append((ticker, score))
        except Exception:
            scores.append((ticker, float("nan")))

    # Push NaN entries to the end regardless of sort direction
    valid = [(t, s) for t, s in scores if not (s != s)]  # NaN check
    invalid = [t for t, s in scores if s != s]
    valid.sort(key=lambda x: x[1], reverse=not bearish)
    ranked = [t for t, _ in valid] + invalid
    return ranked[:n]


def parse_tickers(raw: str) -> list[str]:
    tickers = [part.strip().upper() for part in raw.replace("\n", ",").split(",")]
    clean_tickers = []
    for ticker in tickers:
        if ticker and ticker not in clean_tickers:
            clean_tickers.append(ticker)
    return clean_tickers


def category_universe(selected_categories: list[str]) -> list[str]:
    universe = []
    for category in selected_categories:
        for ticker in STOCK_CATEGORIES.get(category, []):
            if ticker not in universe:
                universe.append(ticker)
    return universe


def ticker_categories(ticker: str) -> str:
    categories = [
        category
        for category, tickers in STOCK_CATEGORIES.items()
        if ticker.upper() in tickers
    ]
    return ", ".join(categories) if categories else "Watchlist"


def build_scan_list(watchlist: list[str], universe: list[str]) -> list[str]:
    scan_list = []
    for ticker in [*watchlist, *universe]:
        if ticker not in scan_list:
            scan_list.append(ticker)
    return scan_list


def _make_altair_chart(chart_df: pd.DataFrame, axis_fmt: str, color: str = "#4c9be8") -> alt.Chart:
    return (
        alt.Chart(chart_df)
        .mark_line(color=color)
        .encode(
            x=alt.X("Date:T", title=None, axis=alt.Axis(format=axis_fmt)),
            y=alt.Y("Close:Q", title=None, scale=alt.Scale(zero=False)),
            tooltip=[
                alt.Tooltip("Date:T", title="Date"),
                alt.Tooltip("Close:Q", format=".2f", title="Price ($)"),
            ],
        )
        .properties(height=160)
        .interactive()
    )


def _render_chart_card(col, ticker: str, timeframe: str, color: str = "#4c9be8") -> None:
    with col:
        with st.spinner(f"Loading {ticker}…"):
            df, label = get_chart_data(ticker, timeframe)
        if df.empty:
            st.warning(f"{ticker}: data unavailable")
            return
        price = df["Close"].iloc[-1]
        period_return = (price / df["Close"].iloc[0] - 1) * 100
        st.metric(label=ticker, value=f"${price:,.2f}", delta=f"{period_return:+.1f}% ({timeframe})")
        st.caption(label)
        axis_fmt = TIMEFRAME_OPTIONS[timeframe]["axis_fmt"]
        st.altair_chart(_make_altair_chart(df.reset_index(), axis_fmt, color), use_container_width=True)


def _render_auth_ui() -> None:
    st.title("Stock Signal App")
    st.caption("Sign in to save your favourites across sessions.")
    st.markdown("---")

    _, center, _ = st.columns([1, 1.6, 1])
    with center:
        login_tab, register_tab = st.tabs(["Log in", "Create account"])

        with login_tab:
            with st.form("login_form"):
                username = st.text_input("Username")
                password = st.text_input("Password", type="password")
                remember_me = st.checkbox("Remember me for 30 days")
                submitted = st.form_submit_button("Log in", use_container_width=True, type="primary")
            if submitted:
                if not username or not password:
                    st.warning("Please enter your username and password.")
                else:
                    user_id, error = _login_user(username, password)
                    if error:
                        st.error(error)
                    else:
                        st.session_state.user_id = user_id
                        st.session_state.username = username.strip()
                        st.session_state.starred = _load_favourites(user_id)
                        if remember_me:
                            token = _create_remember_token(user_id)
                            st.query_params["token"] = token
                        st.rerun()

        with register_tab:
            with st.form("register_form"):
                new_username = st.text_input("Choose a username")
                new_password = st.text_input("Choose a password", type="password")
                confirm_password = st.text_input("Confirm password", type="password")
                reg_submitted = st.form_submit_button("Create account", use_container_width=True, type="primary")
            if reg_submitted:
                if new_password != confirm_password:
                    st.error("Passwords do not match.")
                else:
                    error = _register_user(new_username, new_password)
                    if error:
                        st.error(error)
                    else:
                        st.success("Account created! You can now log in.")


def main() -> None:
    st.set_page_config(page_title="Stock Signal App", page_icon=":chart_with_upwards_trend:", layout="wide")
    _init_db()

    if "user_id" not in st.session_state:
        token = st.query_params.get("token")
        if token:
            user_id = _validate_remember_token(token)
            if user_id is not None:
                username = _get_username_by_id(user_id)
                if username:
                    st.session_state.user_id = user_id
                    st.session_state.username = username
                    st.session_state.starred = _load_favourites(user_id)
                    st.rerun()
        _render_auth_ui()
        return

    st.title("Stock Signal App")
    st.caption(
        "Research assistant for market, news, social, company, and political signals. "
        "Outputs are candidates to review, not financial advice."
    )

    if "starred" not in st.session_state:
        st.session_state.starred = _load_favourites(st.session_state.user_id)
    if "home_tf" not in st.session_state:
        st.session_state.home_tf = "1W"
    if "scan_results" not in st.session_state:
        st.session_state.scan_results = None
    if "scan_watchlist" not in st.session_state:
        st.session_state.scan_watchlist = []
    if "scan_suggestion_count" not in st.session_state:
        st.session_state.scan_suggestion_count = 10
    if "search_ticker" not in st.session_state:
        st.session_state.search_ticker = None

    with st.sidebar:
        user_col, logout_col = st.columns([2, 1])
        user_col.markdown(f"**{st.session_state.username}**")
        if logout_col.button("Log out", use_container_width=True):
            token = st.query_params.get("token")
            if token:
                _delete_remember_token(token)
                st.query_params.clear()
            for key in ("user_id", "username", "starred"):
                st.session_state.pop(key, None)
            st.rerun()
        st.divider()
        st.header("Scan Settings")
        watchlist_input = st.text_area(
            "My watchlist",
            value=DEFAULT_WATCHLIST,
            height=90,
            help="Tickers you always want analysed, pinned at the top of results.",
        )
        st.markdown("**Outside suggestion categories**")
        _btn1, _btn2 = st.columns(2)
        if _btn1.button("Select all", use_container_width=True):
            for _cat in STOCK_CATEGORIES:
                st.session_state[f"cat_{_cat}"] = True
        if _btn2.button("Clear all", use_container_width=True):
            for _cat in STOCK_CATEGORIES:
                st.session_state[f"cat_{_cat}"] = False
        selected_categories = [
            cat for cat in STOCK_CATEGORIES
            if st.checkbox(cat, value=True, key=f"cat_{cat}")
        ]
        suggestion_count = st.slider("Number of outside suggestions", min_value=1, max_value=25, value=10)
        alert_threshold = st.slider("Alert threshold (score)", min_value=50, max_value=95, value=70)
        notification_methods = st.multiselect(
            "Notification methods",
            ["Email", "Telegram", "Discord"],
        )
        send_alert = bool(notification_methods)

        email_creds: dict = {}
        tg_creds: dict = {}
        discord_creds: dict = {}

        if "Email" in notification_methods:
            with st.expander("✉️ Email settings", expanded=True):
                email_creds["to"] = st.text_input(
                    "Send alert to (your email address)", placeholder="you@example.com", key="ui_email_to"
                )
                st.caption("The alert is sent from the configured sender account (set in .env).")

        if "Telegram" in notification_methods:
            with st.expander("📱 Telegram settings", expanded=True):
                tg_creds["chat_id"] = st.text_input(
                    "Recipient chat ID",
                    placeholder="-100123456789",
                    key="ui_tg_chat",
                    help="The recipient messages @userinfobot on Telegram to get their chat ID.",
                )
                st.caption(
                    "The alert is sent from the configured bot (set in .env). "
                    "Recipient must message your bot once to activate the chat."
                )

        if "Discord" in notification_methods:
            with st.expander("🎮 Discord settings", expanded=True):
                discord_creds["user_id"] = st.text_input(
                    "Recipient Discord user ID",
                    placeholder="123456789012345678",
                    key="ui_discord_uid",
                    help="Right-click the recipient in Discord → Copy User ID (requires Developer Mode).",
                )
                st.caption(
                    "Bot token stored in .env (DISCORD_BOT_TOKEN). "
                    "Falls back to DISCORD_WEBHOOK_URL if no user ID is given."
                )

        st.info("Watchlist stocks are always analysed and pinned at the top. Outside suggestions come from the selected categories.")
        if st.session_state.starred:
            st.markdown("**Starred stocks**")
            st.caption(", ".join(sorted(st.session_state.starred)))
            if st.button("Clear all stars", use_container_width=True):
                st.session_state.starred = set()
                _save_favourites(st.session_state.user_id, st.session_state.starred)
                st.rerun()

    watchlist = parse_tickers(watchlist_input)
    universe = category_universe(selected_categories)
    tickers = build_scan_list(watchlist, universe)

    run_clicked = st.button("Run analysis", type="primary")

    if run_clicked:
        if not tickers:
            st.warning("Add at least one ticker to your watchlist or select at least one category.")
        else:
            progress = st.progress(0)
            new_results: list[SignalResult] = []
            for index, ticker in enumerate(tickers, start=1):
                with st.spinner(f"Analyzing {ticker}..."):
                    new_results.append(analyze_ticker(ticker))
                progress.progress(index / len(tickers))
            st.session_state.scan_results = new_results
            st.session_state.scan_watchlist = list(watchlist)
            st.session_state.scan_suggestion_count = suggestion_count

    if st.session_state.scan_results is not None:
        if st.button("← Back to overview", key="back_btn"):
            st.session_state.scan_results = None
            st.rerun()

        results = st.session_state.scan_results
        saved_watchlist = st.session_state.scan_watchlist
        saved_suggestion_count = st.session_state.scan_suggestion_count

        watchlist_results = sorted(
            [item for item in results if item.ticker in saved_watchlist],
            key=lambda item: item.score,
            reverse=True,
        )
        other_results = sorted(
            [item for item in results if item.ticker not in saved_watchlist],
            key=lambda item: item.score,
            reverse=True,
        )
        suggestion_results = other_results[:saved_suggestion_count]
        displayed_results = [*watchlist_results, *suggestion_results]

        st.subheader("My Watchlist")
        if watchlist_results:
            watchlist_table = pd.DataFrame(
                [
                    {
                        "Ticker": item.ticker,
                        "Company": item.company,
                        "Category": ticker_categories(item.ticker),
                        "Score": item.score,
                        "Verdict": item.verdict,
                        "Risk": item.risk,
                        "Holding Window": item.holding_window,
                        "Price": item.price,
                    }
                    for item in watchlist_results
                ]
            )
            st.dataframe(watchlist_table, use_container_width=True, hide_index=True)
        else:
            st.write("No watchlist tickers were entered.")

        st.subheader("Outside Suggestions")
        st.caption(f"Showing top {len(suggestion_results)} of {len(other_results)} analysed non-watchlist stocks.")
        suggestions_table = pd.DataFrame(
            [
                {
                    "Ticker": item.ticker,
                    "Company": item.company,
                    "Category": ticker_categories(item.ticker),
                    "Score": item.score,
                    "Verdict": item.verdict,
                    "Risk": item.risk,
                    "Holding Window": item.holding_window,
                    "Price": item.price,
                    "Target": item.target_price,
                }
                for item in suggestion_results
            ]
        )
        if not suggestions_table.empty:
            st.dataframe(suggestions_table, use_container_width=True, hide_index=True)
        else:
            st.write("No non-watchlist stocks were scanned.")

        _VERDICT_COLOR = {"Buy candidate": "green", "Watch closely": "orange"}

        for item in displayed_results:
            group = "Watchlist" if item.ticker in saved_watchlist else "Suggestion"
            is_starred = item.ticker in st.session_state.starred
            verdict_icon = "🟢" if item.verdict == "Buy candidate" else "🟡" if item.verdict == "Watch closely" else "🔴"
            with st.expander(
                f"{'★ ' if is_starred else ''}{verdict_icon} {item.ticker}  ·  {item.company}  ·  Score {item.score}/100  ·  {item.verdict}  [{group}]",
                expanded=False,
            ):
                # ── Header row: star + key metrics ──────────────────────────
                btn_col, score_col, risk_col, price_col, target_col = st.columns([1, 2, 1, 1, 1])
                if is_starred:
                    if btn_col.button("★ Unstar", key=f"star_{item.ticker}", use_container_width=True):
                        st.session_state.starred = st.session_state.starred - {item.ticker}
                        _save_favourites(st.session_state.user_id, st.session_state.starred)
                        st.rerun()
                else:
                    if btn_col.button("☆ Star", key=f"star_{item.ticker}", use_container_width=True):
                        st.session_state.starred = st.session_state.starred | {item.ticker}
                        _save_favourites(st.session_state.user_id, st.session_state.starred)
                        st.rerun()

                score_col.metric("Signal Score", f"{item.score} / 100")
                risk_col.metric("Risk", item.risk)
                price_col.metric("Price", f"${item.price:,.2f}" if item.price else "n/a")
                target_col.metric("Analyst Target", f"${item.target_price:,.2f}" if item.target_price else "n/a")

                # Score bar + verdict + hold window
                st.progress(item.score / 100)
                v_color = _VERDICT_COLOR.get(item.verdict, "red")
                st.markdown(
                    f"**Verdict:** :{v_color}[**{item.verdict}**]"
                    f" &nbsp;|&nbsp; **Sector:** {item.sector}"
                    f" &nbsp;|&nbsp; **Hold:** {item.holding_window}"
                )

                st.divider()

                # ── Price chart ──────────────────────────────────────────────
                st.markdown("**Price Chart (3 months)**")
                _chart_df, _ = get_chart_data(item.ticker, "3M")
                if not _chart_df.empty:
                    _axis_fmt = TIMEFRAME_OPTIONS["3M"]["axis_fmt"]
                    st.altair_chart(
                        _make_altair_chart(_chart_df.reset_index(), _axis_fmt).properties(height=220),
                        use_container_width=True,
                    )
                else:
                    st.caption("Chart data unavailable.")

                st.divider()

                # ── Analysis tabs ────────────────────────────────────────────
                tab_mkt, tab_news, tab_policy, tab_social, tab_peers = st.tabs(
                    ["📊 Market", "📰 News", "⚖️ Policy", "💬 Social", "🔄 Peers"]
                )
                with tab_mkt:
                    st.caption(item.market_summary)
                    st.markdown("**Key signals:**")
                    for point in item.evidence:
                        st.markdown(f"- {point}")

                with tab_news:
                    if item.news_highlights:
                        st.markdown("**Recent headlines:**")
                        for h in item.news_highlights:
                            st.markdown(f"- {h}")
                    st.divider()
                    st.markdown(_coverage_narrative(item.news_sentiment, item.news_highlights, "news"))

                with tab_policy:
                    if item.policy_highlights:
                        st.markdown("**Recent policy & regulatory coverage:**")
                        for h in item.policy_highlights:
                            st.markdown(f"- {h}")
                    st.divider()
                    st.markdown(_coverage_narrative(item.policy_sentiment, item.policy_highlights, "policy/regulatory"))

                with tab_social:
                    if item.social_highlights:
                        st.markdown("**Recent posts:**")
                        for h in item.social_highlights:
                            st.markdown(f"- {h}")
                    st.divider()
                    st.markdown(_coverage_narrative(item.social_sentiment, item.social_highlights, "social"))
                    st.caption("⚠️ Social posts are unverified market chatter — treat as sentiment signal only.")

                with tab_peers:
                    st.markdown(item.peer_summary)

                st.divider()

                # ── Trade levels ─────────────────────────────────────────────
                lvl = _sell_levels(item)
                if lvl:
                    st.markdown("**Trade levels**")
                    tp_col, sl_col = st.columns(2)
                    tp_col.metric(
                        "🎯 Take Profit",
                        f"${lvl['take_profit']:,.2f}",
                        lvl["tp_source"],
                        delta_color="normal",
                    )
                    sl_col.metric(
                        "🛑 Stop Loss",
                        f"${lvl['stop_loss']:,.2f}",
                        f"−{lvl['stop_pct']:.0%} from entry",
                        delta_color="inverse",
                    )
                    st.caption(
                        f"Exit rules: take profit above ${lvl['take_profit']:,.2f} · "
                        f"stop loss below ${lvl['stop_loss']:,.2f} · "
                        f"rescan if score drops below 55."
                    )

                # ── Sources (flat, no nested expander) ───────────────────────
                if item.source_links:
                    st.divider()
                    st.markdown("**🔗 Sources**")
                    for link in item.source_links:
                        st.markdown(f"- {link}")

        if run_clicked and send_alert:
            for method in notification_methods:
                with st.spinner(f"Sending {method} alert..."):
                    if method == "Email":
                        status = send_email(
                            displayed_results, alert_threshold,
                            email_to=email_creds.get("to") or None,
                        )
                    elif method == "Telegram":
                        status = send_telegram(
                            displayed_results, alert_threshold,
                            chat_id=tg_creds.get("chat_id") or None,
                        )
                    else:
                        status = send_discord(
                            displayed_results, alert_threshold,
                            user_id=discord_creds.get("user_id") or None,
                        )
                st.toast(status)
                st.write(status)

        st.caption(f"Last scan: {datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')}")

    else:
        st.markdown("---")

        hdr_col, tf_col = st.columns([5, 1])
        hdr_col.subheader("Market Overview")
        home_tf = tf_col.selectbox(
            "Timeframe",
            list(TIMEFRAME_OPTIONS.keys()),
            index=list(TIMEFRAME_OPTIONS.keys()).index(st.session_state.home_tf),
            key="home_tf",
            label_visibility="collapsed",
        )
        hdr_col.caption(
            "Live price charts from Yahoo Finance, cached every 15 min. "
            "The timeframe dropdown applies to all category, favourites, and search charts."
        )

        starred_tickers = sorted(st.session_state.starred)
        tab_labels = ["⭐ My Favourites", "🔍 Search"] + list(HOME_FEATURED.keys())
        tabs = st.tabs(tab_labels)

        # --- Favourites tab ---
        with tabs[0]:
            if not starred_tickers:
                st.info(
                    "You haven't starred any stocks yet. "
                    "Run an analysis and click ☆ Star on a result, or search for a stock below."
                )
            else:
                cols_per_row = 3
                for row_start in range(0, len(starred_tickers), cols_per_row):
                    row_tickers = starred_tickers[row_start : row_start + cols_per_row]
                    cols = st.columns(cols_per_row)
                    for col, ticker in zip(cols, row_tickers):
                        _render_chart_card(col, ticker, home_tf, color="#f5c518")
                        if col.button(f"✕ Remove {ticker}", key=f"unfav_{ticker}", use_container_width=True):
                            st.session_state.starred = st.session_state.starred - {ticker}
                            _save_favourites(st.session_state.user_id, st.session_state.starred)
                            st.rerun()

        # --- Search tab ---
        with tabs[1]:
            with st.form("stock_search_form"):
                s_col, btn_col = st.columns([4, 1])
                search_query = s_col.text_input(
                    "Ticker", placeholder="e.g. TSLA, BRK-B, ASML", label_visibility="collapsed"
                )
                submitted = btn_col.form_submit_button("Search", use_container_width=True, type="primary")

            if submitted and search_query.strip():
                st.session_state.search_ticker = search_query.strip().upper()

            if st.session_state.search_ticker:
                ticker = st.session_state.search_ticker
                with st.spinner(f"Loading {ticker}…"):
                    df, label = get_chart_data(ticker, home_tf)
                if df.empty:
                    st.error(f"No data found for **{ticker}**. Check the ticker symbol and try again.")
                else:
                    price = df["Close"].iloc[-1]
                    period_return = (price / df["Close"].iloc[0] - 1) * 100
                    period_high = df["Close"].max()
                    period_low = df["Close"].min()
                    is_starred = ticker in st.session_state.starred

                    name_col, p_col, h_col, l_col, star_col = st.columns([2, 1, 1, 1, 1])
                    name_col.markdown(f"### {ticker}")
                    name_col.caption(label)
                    p_col.metric("Price", f"${price:,.2f}", f"{period_return:+.1f}% ({home_tf})")
                    h_col.metric(f"{home_tf} High", f"${period_high:,.2f}")
                    l_col.metric(f"{home_tf} Low", f"${period_low:,.2f}")
                    if is_starred:
                        if star_col.button("★ Unstar", key="search_unstar"):
                            st.session_state.starred = st.session_state.starred - {ticker}
                            _save_favourites(st.session_state.user_id, st.session_state.starred)
                            st.rerun()
                    else:
                        if star_col.button("☆ Star", key="search_star"):
                            st.session_state.starred = st.session_state.starred | {ticker}
                            _save_favourites(st.session_state.user_id, st.session_state.starred)
                            st.rerun()

                    axis_fmt = TIMEFRAME_OPTIONS[home_tf]["axis_fmt"]
                    st.altair_chart(
                        _make_altair_chart(df.reset_index(), axis_fmt).properties(height=320),
                        use_container_width=True,
                    )
            elif not submitted:
                st.caption("Enter a ticker symbol above and press Search.")

        # --- Category tabs ---
        for tab, (cat_name, pool) in zip(tabs[2:], HOME_FEATURED.items()):
            with tab:
                if cat_name == "💎 Hidden Gems":
                    st.caption(
                        "Under-the-radar stocks worth researching — smaller, newer, or less covered names "
                        "with potentially interesting setups. Higher risk; always do your own due diligence."
                    )
                    chart_color = "#2ca02c"
                elif cat_name == "📉 Bearish Watch":
                    st.warning(
                        "These stocks are highlighted as candidates to monitor for potential decline — "
                        "due to weakening fundamentals, high debt, or structural headwinds. "
                        "This is not a recommendation to short-sell. Always do your own research."
                    )
                    chart_color = "#d62728"
                else:
                    chart_color = "#4c9be8"

                with st.spinner(f"Ranking {cat_name} stocks…"):
                    cat_tickers = _dynamic_tickers(cat_name, tuple(pool), 6)

                cols_per_row = 3
                for row_start in range(0, len(cat_tickers), cols_per_row):
                    row_tickers = cat_tickers[row_start : row_start + cols_per_row]
                    cols = st.columns(cols_per_row)
                    for col, ticker in zip(cols, row_tickers):
                        _render_chart_card(col, ticker, home_tf, color=chart_color)

                st.caption(f"Showing top 6 of {len(pool)} candidates · rankings refresh hourly")

        st.markdown("---")
        st.info("Enter tickers in **My watchlist**, choose categories, then press **Run analysis** for full signals.")


if __name__ == "__main__":
    main()
