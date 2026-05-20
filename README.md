# Stock Signal App

A decision-support app that gathers market data, news, company profile data, and optional social signals, then ranks watchlist stocks alongside category-filtered outside suggestions with a suggested holding window and optional alerts via email, Telegram, or Discord.

This is not financial advice. It is a research assistant that produces candidates to review before making your own decision.

## What It Checks

- Price trend, volatility, momentum, moving averages, and volume via Yahoo Finance
- News and political/regulatory coverage via Google News RSS and GDELT
- Official SEC EDGAR filings for company-source context
- Public Reddit and Stocktwits posts, treated as unverified sentiment
- Optional Reddit sentiment via PRAW (requires API keys)
- Optional alerts via email (Gmail), Telegram bot, or Discord

## Requirements

- Python 3.10 or later

## Setup

```powershell
cd stock_signal_app
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

Edit `.env` if you want alerts or Reddit integration (all optional — the app runs without them).

## Running the App

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```

Open the URL shown in the terminal (usually `http://localhost:8501`).

On first launch the app creates a local SQLite database (`stock_signals.db`) automatically. You will be prompted to create an account before using the app — your account stores your starred stocks across sessions.

## Using the App

1. **Create an account** on the sign-in page, then log in. Check "Remember me for 30 days" to stay signed in across browser sessions.
2. **Enter tickers** in the "My watchlist" field in the sidebar — these are always analysed and pinned at the top of results.
3. **Select categories** (Technology, Financials, AI & Semiconductors, etc.) to pull in outside suggestions beyond your watchlist.
4. **Press "Run analysis"** to fetch signals for all selected tickers.
5. **Star stocks** from the results to save them to your favourites tab on the home screen.
6. **Chart timeframes** on the home screen support 1D, 1W, 1M, 3M, 6M, and 1Y.

## Alert Setup

Pick one or more methods, fill in the relevant values in `.env`, then select them from the "Notification methods" dropdown in the sidebar before running an analysis.

### Email (Gmail)

```text
EMAIL_FROM=you@gmail.com
EMAIL_APP_PASSWORD=xxxx xxxx xxxx xxxx
EMAIL_TO=recipient@example.com
```

Get an App Password at [myaccount.google.com/apppasswords](https://myaccount.google.com/apppasswords) — requires 2-step verification enabled on the sending account.

### Telegram

```text
TELEGRAM_BOT_TOKEN=123456:ABC-...
TELEGRAM_CHAT_ID=123456789
```

1. Message [@BotFather](https://t.me/botfather) on Telegram and create a bot — copy the token.
2. Send any message to your bot, then open `https://api.telegram.org/bot<TOKEN>/getUpdates` and copy the `id` field from the result.

### Discord

**Option A — Webhook (simpler):**

```text
DISCORD_WEBHOOK_URL=https://discord.com/api/webhooks/...
```

In any Discord channel: Edit Channel → Integrations → Webhooks → New Webhook → Copy URL.

**Option B — Bot DM:**

```text
DISCORD_BOT_TOKEN=your-bot-token
DISCORD_USER_ID=your-discord-user-id
```

Right-click your username in Discord → Copy User ID (requires Developer Mode enabled in Discord settings).

## Optional Reddit Setup

```text
REDDIT_CLIENT_ID=
REDDIT_CLIENT_SECRET=
REDDIT_USER_AGENT=stock-signal-app/1.0
SEC_USER_AGENT=stock-signal-app your-email@example.com
```

Register an app at [reddit.com/prefs/apps](https://www.reddit.com/prefs/apps) to get a client ID and secret. Without Reddit keys the app still runs using market, news, SEC, and policy signals.

## Notes

- Watchlist tickers are always analysed and pinned at the top of results.
- Use category filters to choose where outside suggestions come from.
- Use "Number of outside suggestions" to control how many top-ranked non-watchlist results appear.
- Treat "Buy candidate" as "worth researching now," not an instruction to trade.
- Scores can be wrong during fast markets, earnings surprises, macro shocks, or API outages.
- Configure alerts conservatively and review the explanation before acting.
