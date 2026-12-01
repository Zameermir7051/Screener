import html
import json
import os
import smtplib
import time
from datetime import date, datetime, timedelta, timezone
from email.mime.text import MIMEText
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf

IST = timezone(timedelta(hours=5, minutes=30))


def load_config(path: str = "config.json") -> dict:
    with open(Path(path), "r", encoding="utf-8") as f:
        return json.load(f)


def compute_wilder_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Wilder's smoothed RSI matching TradingView / standard Indian broker charts."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)

    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return pd.Series(
        np.where(avg_loss == 0, np.where(avg_gain == 0, 50.0, 100.0), rsi),
        index=close.index,
    )


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    prev_close = df["Close"].shift(1)
    tr = pd.concat(
        [
            df["High"] - df["Low"],
            (df["High"] - prev_close).abs(),
            (df["Low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()


def get_upcoming_earnings(
    ticker_obj: yf.Ticker, today_ist: date, days_ahead: int
) -> str | None:
    """Safely extracts upcoming earnings date across yfinance dict/DataFrame formats."""
    try:
        cal = ticker_obj.calendar
        if cal is None:
            return None

        raw_dates = []
        if isinstance(cal, dict):
            val = cal.get("Earnings Date", [])
            raw_dates = list(val) if isinstance(val, (list, tuple)) else [val]
        elif isinstance(cal, pd.DataFrame) and not cal.empty:
            if "Earnings Date" in cal.index:
                raw_dates = list(cal.loc["Earnings Date"].dropna().values)
            elif "Earnings Date" in cal.columns:
                raw_dates = list(cal["Earnings Date"].dropna().values)

        for d in raw_dates:
            if isinstance(d, (pd.Timestamp, datetime)):
                d = d.date()
            if isinstance(d, date):
                delta = (d - today_ist).days
                if 0 <= delta <= days_ahead:
                    label = "Today" if delta == 0 else f"in {delta}d"
                    return f"{d.strftime('%d %b')} ({label})"
    except Exception:
        return None
    return None


def analyze_ticker(symbol: str, thresholds: dict, today_ist: date) -> dict:
    ticker = yf.Ticker(symbol)
    df = ticker.history(period="1y", interval="1d", auto_adjust=True)

    if df is None or df.empty or len(df) < 25:
        raise ValueError("Insufficient historical candles returned")

    close = df["Close"]
    high = df["High"]
    low = df["Low"]
    volume = df["Volume"]

    ema20 = close.ewm(span=20, adjust=False).mean()
    sma50 = close.rolling(50).mean() if len(df) >= 50 else pd.Series(np.nan, index=df.index)
    sma200 = close.rolling(200).mean() if len(df) >= 200 else pd.Series(np.nan, index=df.index)
    rsi = compute_wilder_rsi(close, period=thresholds["rsi_period"])
    atr = compute_atr(df, period=14)
    avg_vol20 = volume.rolling(20).mean()

    curr_close = float(close.iloc[-1])
    prev_close = float(close.iloc[-2])
    pct_change = ((curr_close - prev_close) / prev_close) * 100.0

    curr_high = float(high.iloc[-1])
    curr_low = float(low.iloc[-1])
    pivot = (curr_high + curr_low + curr_close) / 3.0
    r1 = 2 * pivot - curr_low
    s1 = 2 * pivot - curr_high

    curr_rsi = float(rsi.iloc[-1])
    curr_atr = float(atr.iloc[-1]) if pd.notna(atr.iloc[-1]) else 0.0
    curr_vol = float(volume.iloc[-1])
    curr_avg_vol = float(avg_vol20.iloc[-1]) if pd.notna(avg_vol20.iloc[-1]) else 0.0
    vol_ratio = (curr_vol / curr_avg_vol) if curr_avg_vol > 0 else 0.0

    curr_ema20 = float(ema20.iloc[-1])
    prev_ema20 = float(ema20.iloc[-2])
    curr_sma50 = float(sma50.iloc[-1]) if pd.notna(sma50.iloc[-1]) else None
    prev_sma50 = float(sma50.iloc[-2]) if pd.notna(sma50.iloc[-2]) else None
    curr_sma200 = float(sma200.iloc[-1]) if pd.notna(sma200.iloc[-1]) else None
    prev_sma200 = float(sma200.iloc[-2]) if pd.notna(sma200.iloc[-2]) else None

    signals = []

    if curr_rsi <= thresholds["rsi_oversold"]:
        signals.append(f"RSI Oversold ({curr_rsi:.1f})")
    elif curr_rsi >= thresholds["rsi_overbought"]:
        signals.append(f"RSI Overbought ({curr_rsi:.1f})")

    if curr_sma50 is not None and prev_sma50 is not None:
        if prev_ema20 <= prev_sma50 and curr_ema20 > curr_sma50:
            signals.append("Bullish 20EMA/50SMA Cross")
        elif prev_ema20 >= prev_sma50 and curr_ema20 < curr_sma50:
            signals.append("Bearish 20EMA/50SMA Cross")

    if curr_sma200 is not None and prev_sma200 is not None:
        if prev_close <= prev_sma200 and curr_close > curr_sma200:
            signals.append("Reclaimed 200 SMA")
        elif prev_close >= prev_sma200 and curr_close < curr_sma200:
            signals.append("Lost 200 SMA")

    if vol_ratio >= thresholds["volume_spike_multiplier"]:
        signals.append(f"Volume Spike ({vol_ratio:.1f}x)")

    trend = "Neutral"
    if curr_sma50 is not None:
        if curr_close > curr_ema20 > curr_sma50:
            trend = "Uptrend"
        elif curr_close < curr_ema20 < curr_sma50:
            trend = "Downtrend"

    earnings = get_upcoming_earnings(
        ticker, today_ist, thresholds["earnings_lookahead_days"]
    )

    return {
        "symbol": symbol.replace(".NS", "").replace(".BO", " (BSE)"),
        "raw_symbol": symbol,
        "close": curr_close,
        "pct_change": pct_change,
        "rsi": curr_rsi,
        "vol_ratio": vol_ratio,
        "atr": curr_atr,
        "s1": s1,
        "r1": r1,
        "ema20": curr_ema20,
        "sma50": curr_sma50,
        "sma200": curr_sma200,
        "trend": trend,
        "signals": signals,
        "earnings": earnings,
        "as_of": df.index[-1].strftime("%d %b"),
    }


def build_html_report(
    results: list[dict],
    errors: list[tuple[str, str]],
    now_ist: datetime,
    include_quiet: bool,
) -> str:
    triggered = [r for r in results if r["signals"]]
    earnings_soon = [r for r in results if r["earnings"]]
    quiet = [r for r in results if not r["signals"]]

    lines = [
        f"<b>NSE/BSE Pre-Market Brief — {now_ist.strftime('%d %b %Y, %I:%M %p IST')}</b>",
        f"Scanned: {len(results)} stocks | Alerts: {len(triggered)} | Earnings: {len(earnings_soon)}",
        "",
    ]

    if triggered:
        lines.append("<b>HIGH-PRIORITY TRIGGERS</b>")
        for r in triggered:
            sign = "+" if r["pct_change"] >= 0 else ""
            sigs = ", ".join(r["signals"])
            sym = html.escape(r["symbol"])
            lines.append(
                f"• <b>{sym}</b> ₹{r['close']:.2f} ({sign}{r['pct_change']:.2f}%) | {r['trend']}\n"
                f"  Signals: <i>{html.escape(sigs)}</i>\n"
                f"  RSI: {r['rsi']:.1f} | Vol: {r['vol_ratio']:.1f}x | ATR: ₹{r['atr']:.1f}\n"
                f"  Limit Ref → S1: ₹{r['s1']:.2f} | R1: ₹{r['r1']:.2f}"
            )
        lines.append("")
    else:
        lines.append("<b>HIGH-PRIORITY TRIGGERS</b>\n• No threshold triggers today.\n")

    if earnings_soon:
        lines.append("<b>UPCOMING EARNINGS (EVENT RISK)</b>")
        for r in earnings_soon:
            lines.append(
                f"• <b>{html.escape(r['symbol'])}</b> — {html.escape(r['earnings'])} "
                f"(Close ₹{r['close']:.2f}, RSI {r['rsi']:.1f})"
            )
        lines.append("")

    if include_quiet and quiet:
        lines.append("<b>WATCHLIST SNAPSHOT (NO ALERTS)</b>")
        for r in quiet:
            sign = "+" if r["pct_change"] >= 0 else ""
            lines.append(
                f"• {html.escape(r['symbol'])}: ₹{r['close']:.2f} ({sign}{r['pct_change']:.1f}%) "
                f"| RSI {r['rsi']:.0f} | {r['trend']}"
            )
        lines.append("")

    if errors:
        lines.append("<b>FETCH ERRORS</b>")
        for sym, msg in errors:
            lines.append(f"• {html.escape(sym)}: {html.escape(msg)}")

    return "\n".join(lines).strip()


def send_telegram(html_message: str) -> None:
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        return

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    max_len = 4000
    chunks = []
    current = ""

    for line in html_message.split("\n"):
        if len(current) + len(line) + 1 > max_len:
            chunks.append(current)
            current = line
        else:
            current = f"{current}\n{line}" if current else line
    if current:
        chunks.append(current)

    for chunk in chunks:
        resp = requests.post(
            url,
            json={
                "chat_id": chat_id,
                "text": chunk,
                "parse_mode": "HTML",
                "disable_web_page_preview": True,
            },
            timeout=20,
        )
        resp.raise_for_status()


def send_email(html_message: str, now_ist: datetime) -> None:
    user = os.getenv("GMAIL_USER")
    app_password = os.getenv("GMAIL_APP_PASSWORD")
    recipient = os.getenv("EMAIL_TO")
    if not (user and app_password and recipient):
        return

    body = f"<div style='font-family:Arial,sans-serif;line-height:1.5'>{html_message.replace(chr(10), '<br>')}</div>"
    msg = MIMEText(body, "html")
    msg["Subject"] = f"NSE/BSE Pre-Market Brief — {now_ist.strftime('%d %b %Y')}"
    msg["From"] = user
    msg["To"] = recipient

    with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=20) as server:
        server.login(user, app_password)
        server.sendmail(user, [recipient], msg.as_string())


def main() -> None:
    config = load_config()
    now_ist = datetime.now(IST)
    today_ist = now_ist.date()

    results = []
    errors = []

    for symbol in config["tickers"]:
        try:
            data = analyze_ticker(symbol, config["thresholds"], today_ist)
            results.append(data)
        except Exception as exc:
            errors.append((symbol, str(exc)))
        time.sleep(0.4)

    # Sort triggered items by most extreme RSI deviation from 50
    results.sort(key=lambda r: (len(r["signals"]) == 0, -abs(r["rsi"] - 50)))

    report = build_html_report(
        results, errors, now_ist, config.get("include_quiet_watchlist", True)
    )

    print(report)
    send_telegram(report)
    send_email(report, now_ist)


if __name__ == "__main__":
    main()
