"""
Indian Stock Next-Day Trend Analyzer (NSE / BSE)
Run:  streamlit run app.py
Educational use only. Not investment advice.
"""

import calendar
import html
import math
import re
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, time, timedelta, timezone

import feedparser
import pandas as pd
import streamlit as st
import yfinance as yf

IST = timezone(timedelta(hours=5, minutes=30))
BANDS = (2, 5, 10, 20)

POSITIVE = [
    r"surg\w*", r"soar\w*", r"rall(y|ies|ied)", r"jump\w*", r"gain(s|ed)?", r"ris(e|es|ing)", r"rose",
    r"climb\w*", r"zoom\w*", r"upgrad\w*", r"outperform\w*", r"buy (rating|call)", r"beats?",
    r"record (high|profit|revenue)", r"52[- ]week high", r"upper circuit", r"bags?", r"wins?",
    r"order win", r"dividend", r"bonus (issue|share\w*)", r"buyback", r"expan(d|ds|sion)",
    r"acqui(res?|sition)", r"approval", r"bullish", r"turnaround", r"target (price )?(raised|hiked)",
]
NEGATIVE = [
    r"fall(s|ing|en)?", r"fell", r"drop(s|ped)?", r"declin\w*", r"slump\w*", r"plung\w*", r"crash\w*",
    r"tank(s|ed)?", r"slid(es?)?", r"downgrad\w*", r"underperform\w*", r"sell (rating|call)",
    r"miss(es|ed)?", r"loss(es)?", r"52[- ]week low", r"lower circuit", r"fraud", r"scam", r"probe",
    r"raid\w*", r"penalty", r"fined", r"default\w*", r"resign\w*", r"bearish", r"weak\w*",
    r"lawsuit", r"ban(s|ned)?", r"pledge\w*", r"insolvency", r"target (price )?(cut|lowered)",
]
# Phrases where a single word would give the wrong meaning
OVERRIDES = {
    r"loss(es)? (narrow\w*|shrink\w*|declin\w*)": 1,
    r"(narrow\w*|trim\w*|cuts?) (its )?loss(es)?": 1,
    r"profit (falls?|drops?|declines?|slumps?|plunges?)": -1,
    r"(cuts?|reduces?) (its )?debt": 1,
    r"debt[- ]free": 1,
}


# ---------------------------------------------------------------- data
@st.cache_data(ttl=300, show_spinner=False)
def load_history(user_input):
    """Return (symbol, DataFrame). Tries .NS then .BO if no suffix is typed."""
    s = user_input.strip().upper().replace(" ", "")
    if s.endswith((".NS", ".BO")):
        candidates = [s]
    else:
        candidates = [s + ".BO"] if s.isdigit() else [s + ".NS", s + ".BO"]
    for sym in candidates:
        # 6 months gives RSI enough warm-up; the chart shows only the last month
        df = yf.Ticker(sym).history(period="6mo", interval="1d", auto_adjust=False)
        if df is not None and not df.empty:
            df = df.dropna(subset=["Open", "High", "Low", "Close"])
            if len(df) >= 2:
                return sym, df
    raise ValueError(
        f"No data for '{user_input}'. Check the ticker on finance.yahoo.com "
        "(NSE ends in .NS, BSE in .BO). Yahoo may also be rate-limiting; try again in a few minutes."
    )


@st.cache_data(ttl=3600, show_spinner=False)
def company_name(symbol):
    try:
        info = yf.Ticker(symbol).info
        return info.get("longName") or info.get("shortName") or symbol.split(".")[0]
    except Exception:
        return symbol.split(".")[0]


# ---------------------------------------------------------- indicators
def rsi(close, period=14):
    """Wilder's RSI."""
    if len(close) <= period:
        return None
    delta = close.diff().dropna()
    gain, loss = delta.clip(lower=0), -delta.clip(upper=0)
    avg_gain, avg_loss = gain.iloc[:period].mean(), loss.iloc[:period].mean()
    for g, l in zip(gain.iloc[period:], loss.iloc[period:]):
        avg_gain = (avg_gain * (period - 1) + g) / period
        avg_loss = (avg_loss * (period - 1) + l) / period
    if avg_loss == 0:
        return 100.0 if avg_gain > 0 else 50.0
    return 100 - 100 / (1 + avg_gain / avg_loss)


def circuit_hit(row, prev_close):
    """Return (direction, band) if the day closed at a likely circuit, else (0, None)."""
    if prev_close <= 0:
        return 0, None
    pct = (row["Close"] / prev_close - 1) * 100
    tol = max(0.15, 0.05 / prev_close * 100)  # one tick matters for cheap stocks
    band = min(BANDS, key=lambda b: abs(abs(pct) - b))
    if abs(abs(pct) - band) > tol:
        return 0, None
    eps = max(0.011, row["Close"] * 0.0005)
    if pct > 0 and row["High"] - row["Close"] <= eps:
        return 1, band
    if pct < 0 and row["Close"] - row["Low"] <= eps:
        return -1, band
    return 0, None


def circuit_streak(df):
    """(direction, band, consecutive days) ending on the latest day."""
    direction, band, days = 0, None, 0
    for i in range(len(df) - 1, 0, -1):
        d, b = circuit_hit(df.iloc[i], df["Close"].iloc[i - 1])
        if d == 0 or (direction and d != direction):
            break
        if not direction:
            direction, band = d, b
        days += 1
    return direction, band, days


def recent_band(df, lookback=22):
    for i in range(len(df) - 1, max(0, len(df) - lookback), -1):
        d, b = circuit_hit(df.iloc[i], df["Close"].iloc[i - 1])
        if d:
            return b
    return None


def limits(close, band, tick=0.05):
    upper = math.floor(round(close * (1 + band / 100) / tick, 6)) * tick
    lower = math.ceil(round(close * (1 - band / 100) / tick, 6)) * tick
    return round(upper, 2), round(lower, 2)


def compute_metrics(df, now=None):
    now = now or datetime.now(IST)
    close, vol = df["Close"], df["Volume"]
    last, prev = close.iloc[-1], close.iloc[-2]
    last_date = df.index[-1].date()
    prior_vol = vol.iloc[-11:-1]
    avg_vol = prior_vol.mean() if len(prior_vol) else 0
    direction, band, streak = circuit_streak(df)
    known_band = band or recent_band(df)
    return {
        "last": float(last),
        "change": float((last / prev - 1) * 100),
        "sma20": float(close.iloc[-20:].mean()) if len(close) >= 20 else None,
        "rsi": rsi(close),
        "volume": float(vol.iloc[-1]),
        "avg_vol": float(avg_vol),
        "vol_ratio": float(vol.iloc[-1] / avg_vol) if avg_vol > 0 else None,
        "date": last_date,
        "live": last_date == now.date() and now.time() < time(15, 45),
        "stale": (now.date() - last_date).days > 5,
        "locked": bool(df["High"].iloc[-1] == df["Low"].iloc[-1]),
        "circuit_dir": direction,
        "streak": streak,
        "band": known_band or 20,
        "band_assumed": known_band is None,
    }


# ---------------------------------------------------------------- news
def score_headline(title):
    text = title.lower()
    score = 0
    for pattern, value in OVERRIDES.items():
        text, n = re.subn(rf"\b(?:{pattern})\b", " ", text)
        score += value * n
    score += sum(bool(re.search(rf"\b(?:{p})\b", text)) for p in POSITIVE)
    score -= sum(bool(re.search(rf"\b(?:{p})\b", text)) for p in NEGATIVE)
    return "Positive" if score > 0 else "Negative" if score < 0 else "Neutral"


NEWS_SITES = [
    "moneycontrol.com", "economictimes.indiatimes.com", "business-standard.com",
    "livemint.com", "thehindubusinessline.com", "financialexpress.com",
    "cnbctv18.com", "ndtvprofit.com",
]


def fetch_feed(query):
    url = ("https://news.google.com/rss/search?q=" + urllib.parse.quote(query)
           + "&hl=en-IN&gl=IN&ceid=IN:en")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=10) as resp:
        return feedparser.parse(resp.read()).entries


def stamp(entry):
    parsed = entry.get("published_parsed")
    return calendar.timegm(parsed) if parsed else 0


@st.cache_data(ttl=600, show_spinner=False)
def fetch_news(name, limit=20):
    """Headlines from Google News: each site in NEWS_SITES plus a general search."""
    clean = re.sub(r"\b(limited|ltd)\b\.?", "", name, flags=re.I).strip(" .,-")
    queries = [f'"{clean}" site:{site} when:30d' for site in NEWS_SITES]
    queries.append(f'"{clean}" (share OR stock) when:30d')

    def safe(query):
        try:
            return fetch_feed(query)
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=5) as pool:
        results = list(pool.map(safe, queries))
    failed = sum(r is None for r in results)
    if failed == len(results):
        return [], "News could not be loaded. Try again after a few minutes."

    news, seen = [], set()
    entries = sorted((e for r in results if r for e in r), key=stamp, reverse=True)
    for e in entries:
        source = e.get("source", {}).get("title", "")
        title = e.get("title", "")
        if source and title.endswith(f" - {source}"):
            title = title[: -len(source) - 3]
        key = re.sub(r"\W+", "", title.lower())
        if not key or key in seen:
            continue
        seen.add(key)
        date = datetime.fromtimestamp(stamp(e), IST).strftime("%d %b %Y") if stamp(e) else ""
        news.append({"title": title, "link": e.get("link", ""), "source": source,
                     "date": date, "sentiment": score_headline(title)})
        if len(news) == limit:
            break
    error = f"{failed} of {len(results)} news searches failed, so the list may be incomplete." if failed else None
    return news, error


# ------------------------------------------------------------ decision
def decide(m, news):
    """Rule-based score. The weights are heuristics, not backtested probabilities."""
    score, reasons = 0.0, []

    if m["sma20"] is None:
        reasons.append("Trend: fewer than 20 days of data, so the 20-day average is not used.")
    else:
        gap = (m["last"] / m["sma20"] - 1) * 100
        if gap > 0.5:
            score += 1.5
            reasons.append(f"Trend: price is {gap:.1f}% above its 20-day average (short-term uptrend).")
        elif gap < -0.5:
            score -= 1.5
            reasons.append(f"Trend: price is {abs(gap):.1f}% below its 20-day average (short-term downtrend).")
        else:
            reasons.append("Trend: price is almost at its 20-day average (no clear direction).")

    ratio = m["vol_ratio"]
    if m["live"]:
        reasons.append("Volume: today's trading is not finished, so volume is not scored.")
    elif ratio is None:
        reasons.append("Volume: no usable volume data (very low liquidity).")
    elif ratio >= 1.5 and m["change"] != 0:
        up = m["change"] > 0
        score += 1.5 if up else -1.5
        reasons.append(f"Volume: {ratio:.1f}x the 10-day average on a {'rising' if up else 'falling'} day "
                       f"(strong {'buying' if up else 'selling'}).")
    elif ratio < 0.5:
        reasons.append(f"Volume: only {ratio:.1f}x the average (thin trading or circuit-locked).")
    else:
        reasons.append(f"Volume: {ratio:.1f}x the 10-day average (nothing unusual).")

    r = m["rsi"]
    if r is None:
        reasons.append("RSI: not enough data.")
    elif m["streak"] >= 2:
        reasons.append(f"RSI {r:.0f}: not scored, because circuit moves distort it.")
    elif r >= 70:
        score -= 1
        reasons.append(f"RSI {r:.0f}: overbought, a pause or fall is more likely.")
    elif r <= 30:
        score += 1
        reasons.append(f"RSI {r:.0f}: oversold, a bounce is possible.")
    elif r >= 55:
        score += 0.5
        reasons.append(f"RSI {r:.0f}: healthy upward momentum.")
    elif r <= 45:
        score -= 0.5
        reasons.append(f"RSI {r:.0f}: momentum is weak.")
    else:
        reasons.append(f"RSI {r:.0f}: balanced.")

    pos = sum(n["sentiment"] == "Positive" for n in news)
    neg = sum(n["sentiment"] == "Negative" for n in news)
    # share of good vs bad headlines, so a long list cannot dominate the score
    score += 1.5 * (pos - neg) / max(pos + neg, 3)
    if news:
        reasons.append(f"News: {pos} positive, {neg} negative, {len(news) - pos - neg} neutral headlines.")
    else:
        reasons.append("News: no recent headlines found, so news is not counted.")

    if m["circuit_dir"]:
        side = "upper" if m["circuit_dir"] > 0 else "lower"
        score += m["circuit_dir"]
        reasons.append(f"Circuit: closed at a likely {m['band']}% {side} circuit "
                       f"({m['streak']} day(s) in a row).")

    if score >= 2:
        signal, color = "BULLISH (Likely to go UP)", "#15803d"
    elif score <= -2:
        signal, color = "BEARISH (Likely to go DOWN)", "#b91c1c"
    else:
        signal, color = "NEUTRAL / SIDEWAYS", "#a16207"
    return signal, color, score, reasons


def analyze(ticker):
    symbol, df = load_history(ticker)
    name = company_name(symbol)
    m = compute_metrics(df)
    news, news_error = fetch_news(name)
    signal, color, score, reasons = decide(m, news)
    return dict(symbol=symbol, name=name, df=df, m=m, news=news, news_error=news_error,
                signal=signal, color=color, score=score, reasons=reasons)


# ------------------------------------------------------------------ UI
CSS = """
<style>
.block-container {max-width: 860px; padding-top: 3rem;}
.grid {display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:10px; margin:10px 0;}
.card {border-radius:12px; padding:12px 14px; color:#fff;}
.card small {opacity:.85; display:block;}
.card b {font-size:1.25rem;}
.signal {border-radius:14px; padding:18px; color:#fff; text-align:center; font-size:1.4rem; font-weight:700;}
</style>
"""
GREEN, RED, AMBER, SLATE = "#15803d", "#b91c1c", "#a16207", "#475569"


def card(label, value, note="", color=SLATE):
    return (f'<div class="card" style="background:{color}"><small>{label}</small>'
            f"<b>{value}</b><small>{note}</small></div>")


def render(res):
    m = res["m"]
    st.subheader(f"{res['name']} ({res['symbol']})")
    st.caption(f"Data as of {m['date']:%d %b %Y}. Yahoo Finance data can be delayed.")

    if m["streak"] >= 2:
        st.error(f"⚠️ {m['streak']} consecutive circuits. Technicals and news may NOT work: "
                 "you may be unable to buy (upper circuit) or sell (lower circuit).")
    elif m["circuit_dir"] or m["locked"]:
        st.warning("⚠️ Possible circuit or locked price today. Treat the signal with caution.")
    if m["stale"]:
        st.warning("⚠️ Last trade is more than 5 days old. The stock may be suspended or illiquid.")
    if m["live"]:
        st.info("Market may still be open. Run again after 3:45 PM IST for a next-day view.")
    if m["avg_vol"] < 10_000:
        st.warning("⚠️ Very low average volume. Prices can be moved easily and exits can be hard.")

    st.markdown(f'<div class="signal" style="background:{res["color"]}">{res["signal"]}</div>',
                unsafe_allow_html=True)
    st.caption(f"Rule score {res['score']:+.2f} (+2 or more = bullish, -2 or less = bearish). "
               "This is not a probability.")

    chg, r, ratio = m["change"], m["rsi"], m["vol_ratio"]
    upper, lower = limits(m["last"], m["band"])
    note = "assumed 20%, check exchange" if m["band_assumed"] else f"estimated {m['band']}% band"
    cards = [
        card("Latest price" if m["live"] else "Last close", f"₹{m['last']:,.2f}", f"{chg:+.2f}%",
             GREEN if chg > 0 else RED if chg < 0 else SLATE),
        card("20-day SMA", f"₹{m['sma20']:,.2f}" if m["sma20"] else "N/A",
             ("price above" if m["last"] >= m["sma20"] else "price below") if m["sma20"] else "",
             (GREEN if m["last"] >= m["sma20"] else RED) if m["sma20"] else SLATE),
        card("RSI (14)", f"{r:.1f}" if r is not None else "N/A",
             "" if r is None else "overbought" if r >= 70 else "oversold" if r <= 30 else "normal range",
             AMBER if r is not None and (r >= 70 or r <= 30) else SLATE),
        card("Volume vs 10-day", f"{ratio:.2f}x" if ratio is not None else "N/A",
             f"{m['volume']:,.0f} shares", AMBER if ratio and (ratio >= 1.5 or ratio < 0.5) else SLATE),
        card("Next upper circuit", f"₹{upper:,.2f}", note, GREEN),
        card("Next lower circuit", f"₹{lower:,.2f}", note, RED),
    ]
    st.markdown(f'<div class="grid">{"".join(cards)}</div>', unsafe_allow_html=True)
    st.caption("If today's session is still open, these limits apply to the session after it closes. "
               "F&O stocks have no fixed circuit (they use a flexible price range).")

    st.markdown("### Why this signal")
    for reason in res["reasons"]:
        st.markdown(f"- {reason}")

    st.markdown("### Last 1 month")
    month = res["df"].copy()
    month["SMA20"] = month["Close"].rolling(20).mean()
    month = month[month.index >= month.index[-1] - pd.DateOffset(months=1)]
    month.index = month.index.date
    st.line_chart(month[["Close", "SMA20"]])
    st.bar_chart(month[["Volume"]])

    st.markdown("### Latest news")
    if res["news_error"]:
        st.warning(res["news_error"])
    if not res["news"] and not res["news_error"]:
        st.write("No headlines in the last 30 days.")
    dots = {"Positive": "🟢", "Negative": "🔴", "Neutral": "⚪"}
    for n in res["news"]:
        link = html.escape(n["link"], quote=True)
        st.markdown(
            f'{dots[n["sentiment"]]} <a href="{link}" target="_blank">{html.escape(n["title"])}</a><br>'
            f'<small>{n["sentiment"]} · {html.escape(n["source"])} · {n["date"]}</small>',
            unsafe_allow_html=True,
        )


def main():
    st.set_page_config(page_title="Indian Stock Trend Analyzer", page_icon="📈")
    st.markdown(CSS, unsafe_allow_html=True)
    st.title("📈 Indian Stock Trend Analyzer")
    with st.form("search"):
        ticker = st.text_input("Stock ticker", placeholder="RELIANCE.NS, TCS.NS, 526081.BO")
        go = st.form_submit_button("Analyze Stock", type="primary")
    if go:
        if not ticker.strip():
            st.warning("Please type a ticker first.")
        else:
            try:
                with st.spinner("Analyzing..."):
                    result = analyze(ticker)
                render(result)
            except Exception as exc:
                st.error(str(exc))
    st.divider()
    st.caption("**Disclaimer:** For educational and research purposes only. This is not investment "
               "advice or a recommendation to buy or sell. Next-day price moves cannot be reliably "
               "predicted. Data may be delayed or wrong. Consult a SEBI-registered investment adviser.")


if __name__ == "__main__":
    main()
