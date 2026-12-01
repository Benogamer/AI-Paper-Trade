#!/usr/bin/env python3
"""
bot.py - KI-gesteuerter Paper-Trading-Bot (Alpaca Paper + Gemini)

Ablauf (einmal pro Tag):
  1. Depot + Markt laden (Alpaca)
  2. Harte Risikoregeln anwenden (Stop-Loss, Teil-Gewinnmitnahme) - unabhaengig von der KI
  3. Kandidaten sammeln (Basis-Universum + Most Actives + Top-Gewinner), Kennzahlen berechnen
  4. Fundamentaldaten (yfinance) + News (Alpaca) fuer die Shortlist holen
  5. Gemini entscheidet: kaufen / verkaufen / halten, Betrag, Begruendung
  6. Code-Sicherheitsnetz prueft jede Entscheidung (Positionsgroesse, Sektor-Limit, Cash-Reserve)
  7. Orders senden (nur Paper!) und Log schreiben (logs/YYYY-MM-DD.md, trade_log.json, equity.csv)

Benoetigte Secrets / Umgebungsvariablen:
  ALPACA_API_KEY, ALPACA_SECRET_KEY, GEMINI_API_KEY

Optionale Umgebungsvariablen:
  BUDGET_USD (1000), DRY_RUN (1 = nichts handeln), FORCE_RUN (1 = auch bei geschlossener Boerse),
  GEMINI_MODEL (gemini-2.5-flash), DATA_FEED (iex | sip)
"""

import json
import math
import os
import re
import sys
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from alpaca.data.enums import Adjustment, DataFeed
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.historical.news import NewsClient
from alpaca.data.requests import NewsRequest, StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.trading.requests import ClosePositionRequest, MarketOrderRequest
from google import genai
from google.genai import types

# ----------------------------------------------------------------------------
# Konfiguration
# ----------------------------------------------------------------------------


def _f(name, default):
    return float(os.environ.get(name, default))


BUDGET_USD = _f("BUDGET_USD", 1000)        # virtuelles Startkapital (Alpaca rechnet in USD)
MAX_POSITION_PCT = 0.15                    # max. 15 % des Budgets pro Aktie
MAX_SECTOR_PCT = 0.30                      # max. 30 % des Budgets pro Sektor/Region
CASH_RESERVE_PCT = 0.10                    # 10 % bleiben immer Cash
MIN_ORDER_USD = 50                         # kleinere Orders lohnen nicht
DEFAULT_ORDER_USD = 100                    # Richtwert pro Kauf
MAX_BUYS_PER_DAY = 3
MAX_POSITIONS = 12
STOP_LOSS_PCT = 0.08                       # bei -8 % automatisch raus
AI_REVIEW_PCT = 0.25                       # ab +25 %: KI muss aktiv ueber Gewinnmitnahme entscheiden
HARD_TAKE_PROFIT_PCT = 0.40                # Notbremse: ab +40 % wird die Haelfte automatisch verkauft
REBUY_BLOCK_DAYS = 14                      # nach Stop-Loss 14 Tage keine Wiederholung
MIN_CONFIDENCE = 0.55
SHORTLIST_SIZE = 20

DRY_RUN = os.environ.get("DRY_RUN", "0") == "1"
FORCE_RUN = os.environ.get("FORCE_RUN", "0") == "1"
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
DATA_FEED = DataFeed.SIP if os.environ.get("DATA_FEED", "iex").lower() == "sip" else DataFeed.IEX

ROOT = Path(__file__).resolve().parent
LOG_DIR = ROOT / "logs"
STATE_FILE = ROOT / "state.json"
TRADE_LOG = ROOT / "trade_log.json"

# Basis-Universum: grosse Aktien quer ueber Sektoren + ETFs fuer internationale Streuung
UNIVERSE = {
    # Technologie
    "AAPL": "Technology", "MSFT": "Technology", "NVDA": "Technology", "AVGO": "Technology",
    # Kommunikation
    "GOOGL": "Communication Services", "META": "Communication Services", "NFLX": "Communication Services",
    # Zyklischer Konsum
    "AMZN": "Consumer Cyclical", "TSLA": "Consumer Cyclical", "HD": "Consumer Cyclical", "MCD": "Consumer Cyclical",
    # Basiskonsum
    "WMT": "Consumer Defensive", "COST": "Consumer Defensive", "PG": "Consumer Defensive",
    "KO": "Consumer Defensive", "PEP": "Consumer Defensive",
    # Gesundheit
    "LLY": "Healthcare", "JNJ": "Healthcare", "UNH": "Healthcare", "ABBV": "Healthcare", "MRK": "Healthcare",
    # Finanzen
    "JPM": "Financial Services", "V": "Financial Services", "MA": "Financial Services", "GS": "Financial Services",
    # Energie
    "XOM": "Energy", "CVX": "Energy",
    # Industrie
    "CAT": "Industrials", "GE": "Industrials", "HON": "Industrials", "UNP": "Industrials",
    # Versorger / Rohstoffe / Immobilien
    "NEE": "Utilities", "DUK": "Utilities", "LIN": "Basic Materials", "PLD": "Real Estate",
    # ETFs: nicht alles auf einen Markt
    "EFA": "ETF-International", "EEM": "ETF-International", "VGK": "ETF-International", "EWJ": "ETF-International",
    "GLD": "ETF-Gold",
}

NOTES = []        # Log-Zeilen fuer das Markdown-Log
TRADES = []       # ausgefuehrte (oder simulierte) Orders dieses Laufs
SECTOR_CACHE = {}  # Symbol -> Sektor (aus yfinance fuer Nicht-Universum-Werte)


def note(msg):
    print(msg, flush=True)
    NOTES.append(msg)


def sfloat(x, default=0.0):
    try:
        v = float(x)
        return default if (math.isnan(v) or math.isinf(v)) else v
    except (TypeError, ValueError):
        return default


def sector_of(sym):
    return UNIVERSE.get(sym) or SECTOR_CACHE.get(sym) or "Unknown"


# ----------------------------------------------------------------------------
# State (persistiert im Repo: state.json)
# ----------------------------------------------------------------------------


def load_state():
    try:
        s = json.loads(STATE_FILE.read_text(encoding="utf-8"))
    except Exception:
        s = {}
    s.setdefault("partial_tp", [])
    s.setdefault("stopped_out", {})
    return s


def save_state(state):
    STATE_FILE.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")


# ----------------------------------------------------------------------------
# Marktdaten
# ----------------------------------------------------------------------------


def build_universe(key, secret):
    """Basis-Universum + dynamische Kandidaten (Most Actives, Top-Gewinner)."""
    extra = set()
    try:
        from alpaca.data.enums import MostActivesBy
        from alpaca.data.historical.screener import ScreenerClient
        from alpaca.data.requests import MarketMoversRequest, MostActivesRequest

        sc = ScreenerClient(key, secret)
        for m in sc.get_most_actives(MostActivesRequest(top=15, by=MostActivesBy.VOLUME)).most_actives:
            extra.add(m.symbol)
        for g in sc.get_market_movers(MarketMoversRequest(top=15)).gainers:
            if g.price and g.price >= 10:
                extra.add(g.symbol)
    except Exception as e:  # Screener ist optional
        note(f"Screener nicht verfuegbar ({e}) - nutze nur Basis-Universum.")
    extra = sorted(s for s in extra if re.fullmatch(r"[A-Z]{1,5}", s) and s not in UNIVERSE)
    return extra


def compute_indicators(g):
    if len(g) < 60:
        return None
    c = g["close"].astype(float)
    price = c.iloc[-1]
    sma50 = c.rolling(50).mean().iloc[-1]
    sma200 = c.rolling(200).mean().iloc[-1] if len(c) >= 200 else np.nan
    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rsi = 100 - 100 / (1 + gain / loss.replace(0, np.nan))
    ret = lambda n: (price / c.iloc[-n - 1] - 1) if len(c) > n else np.nan  # noqa: E731
    vol = c.pct_change().tail(30).std() * np.sqrt(252)
    high52 = c.tail(252).max()
    dollar_vol = float((g["close"] * g["volume"]).tail(30).mean())
    return {
        "preis": round(price, 2),
        "sma50": round(sma50, 2),
        "sma200": None if np.isnan(sma200) else round(sma200, 2),
        "rsi14": round(sfloat(rsi.iloc[-1], 50), 1),
        "rendite_1m_pct": round(sfloat(ret(21)) * 100, 1),
        "rendite_3m_pct": round(sfloat(ret(63)) * 100, 1),
        "rendite_6m_pct": round(sfloat(ret(126)) * 100, 1),
        "volatilitaet_pct": round(sfloat(vol) * 100, 1),
        "abstand_52w_hoch_pct": round((price / high52 - 1) * 100, 1),
        "_dollar_vol": dollar_vol,
    }


def fetch_indicators(data_client, symbols):
    start = datetime.now(timezone.utc) - timedelta(days=430)
    req = StockBarsRequest(
        symbol_or_symbols=symbols,
        timeframe=TimeFrame.Day,
        start=start,
        adjustment=Adjustment.ALL,
        feed=DATA_FEED,
    )
    df = data_client.get_stock_bars(req).df
    out = {}
    if df is None or df.empty:
        return out
    for sym, g in df.groupby(level=0):
        ind = compute_indicators(g.droplevel(0).sort_index())
        if ind:
            out[sym] = ind
    return out


def prescore(ind):
    """Grober quantitativer Vorfilter - die eigentliche Entscheidung trifft die KI."""
    s = 0.0
    if ind["preis"] > ind["sma50"]:
        s += 1
    if ind["sma200"] and ind["sma50"] > ind["sma200"]:
        s += 1
    if ind["sma200"] and ind["preis"] > ind["sma200"]:
        s += 0.5
    s += max(-1, min(1, ind["rendite_3m_pct"] / 20))
    if ind["rsi14"] > 75:
        s -= 1.5
    elif ind["rsi14"] < 35:
        s += 0.3
    if -25 <= ind["abstand_52w_hoch_pct"] <= -5:
        s += 0.5  # Ruecksetzer im Aufwaertstrend
    if ind["volatilitaet_pct"] > 60:
        s -= 0.5
    return s


def pick_shortlist(indicators, held):
    """Top-Kandidaten, aber mit Streuung: erst max. 2 je Sektor, dann nach Score auffuellen."""
    ranked = sorted(indicators, key=lambda s: prescore(indicators[s]), reverse=True)
    chosen, per_sector = [], defaultdict(int)
    for s in ranked:
        if per_sector[sector_of(s)] < 2:
            chosen.append(s)
            per_sector[sector_of(s)] += 1
    for s in ranked:
        if len(chosen) >= SHORTLIST_SIZE:
            break
        if s not in chosen:
            chosen.append(s)
    chosen = chosen[:SHORTLIST_SIZE]
    for h in held:  # Bestehende Positionen immer mitbewerten
        if h not in chosen:
            chosen.append(h)
    return chosen


def fetch_fundamentals(sym):
    try:
        import yfinance as yf

        info = yf.Ticker(sym.replace(".", "-")).info or {}
    except Exception:
        return {}
    if info.get("sector"):
        SECTOR_CACHE[sym] = info["sector"]
    out = {}
    mapping = {
        "trailingPE": "kgv",
        "forwardPE": "kgv_erwartet",
        "pegRatio": "peg",
        "priceToBook": "kbv",
        "profitMargins": "gewinnmarge",
        "revenueGrowth": "umsatzwachstum",
        "debtToEquity": "verschuldung_zu_eigenkapital",
        "returnOnEquity": "eigenkapitalrendite",
    }
    for k, name in mapping.items():
        v = info.get(k)
        if isinstance(v, (int, float)) and not math.isnan(v):
            out[name] = round(v, 3)
    mc = info.get("marketCap")
    if isinstance(mc, (int, float)):
        out["marktkap_mrd_usd"] = round(mc / 1e9, 1)
    return out


def fetch_news(news_client, symbols, per_symbol=3):
    start = datetime.now(timezone.utc) - timedelta(hours=72)
    result = {s: [] for s in symbols}
    seen = set()
    for i in range(0, len(symbols), 8):
        chunk = symbols[i:i + 8]
        try:
            ns = news_client.get_news(
                NewsRequest(symbols=",".join(chunk), start=start, limit=30, include_content=False)
            )
            items = ns.data.get("news", [])
        except Exception as e:
            note(f"News-Abruf fehlgeschlagen fuer {chunk}: {e}")
            continue
        for it in items:
            for s in it.symbols or []:
                if s in result and len(result[s]) < per_symbol and (it.id, s) not in seen:
                    result[s].append(f"{it.created_at:%Y-%m-%d}: {it.headline}")
                    seen.add((it.id, s))
    return result


# ----------------------------------------------------------------------------
# Gemini
# ----------------------------------------------------------------------------

SYSTEM_PROMPT = """Du bist der Portfoliomanager eines kleinen Paper-Trading-Depots (Startkapital ca. 1.000).
Du entscheidest einmal taeglich selbststaendig, was gekauft, verkauft oder gehalten wird.

Strategie:
- KEIN Kerzenmuster-Trading. Entscheide datenbasiert: Bewertung (KGV, erwartetes KGV, PEG, KBV),
  Qualitaet (Marge, Wachstum, Verschuldung, Eigenkapitalrendite), Trend/Momentum (SMA50/200, Renditen, RSI,
  Volatilitaet, Abstand zum 52-Wochen-Hoch) und News-Lage.
- Ziel: langfristig profitables, breit diversifiziertes Portfolio mit kontrolliertem Risiko.
  Bevorzuge Qualitaet zu angemessenem Preis in intaktem Trend; jage keinen ueberhitzten Werten hinterher
  (z. B. RSI > 75 oder extrem hohe Bewertung ohne Wachstum).
- Diversifikation: ca. 8-12 Positionen, mehrere Sektoren, nicht nur USA (ETFs sind erlaubt),
  Richtwert ca. 100 pro Kauf, hoechstens 15 % des Budgets pro Aktie, hoechstens 30 % pro Sektor.
- Du musst NICHT jeden Tag handeln. "Nichts tun" ist eine gute Entscheidung, wenn nichts ueberzeugt.
- Gewinnmitnahme: Ab +25 % Gewinn ("gewinnziel_erreicht_pruefen" = true) MUSST du fuer diese Position
  aktiv entscheiden: weiter halten (wenn sie weiter guenstig bewertet ist, der Trend intakt ist und die News
  gut sind), Teilverkauf oder Komplettverkauf. Begruende die Entscheidung konkret mit Bewertung, RSI und Trend.
  Ueberhitzte Werte (hohe Bewertung, RSI > 75) eher teilverkaufen, unterbewertete Gewinner laufen lassen.
  Notbremse im Code: ab +40 % wird die Haelfte automatisch verkauft, falls du bis dahin nichts getan hast. Verlustbegrenzung: verkaufe, wenn die These nicht mehr stimmt
  (Trendbruch, schlechte Fundamentaldaten, klar negative News).
- Nur Long-Positionen, kein Hebel, nur Symbole aus der Kandidatenliste oder dem Depot.
- Beachte die uebergebenen Limits und Positionen; der Code prueft sie zusaetzlich hart.

Antworte AUSSCHLIESSLICH mit gueltigem JSON in diesem Format (Begruendungen auf Deutsch, kurz):
{
  "marktlage": "2-3 Saetze zur Gesamtlage",
  "entscheidungen": [
    {"symbol": "AAPL", "aktion": "BUY", "betrag_usd": 100, "konfidenz": 0.7, "begruendung": "..."},
    {"symbol": "XOM", "aktion": "SELL", "verkaufsanteil": 0.5, "konfidenz": 0.8, "begruendung": "..."},
    {"symbol": "MSFT", "aktion": "HOLD", "konfidenz": 0.6, "begruendung": "..."}
  ]
}
"BUY" braucht betrag_usd, "SELL" braucht verkaufsanteil (0.1 bis 1.0), "HOLD" nur fuer Depotwerte."""


def parse_json(text):
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.MULTILINE).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if m:
            return json.loads(m.group(0))
        raise


def ask_gemini(api_key, payload):
    client = genai.Client(api_key=api_key)
    prompt = "Hier sind die heutigen Daten:\n" + json.dumps(payload, ensure_ascii=False, indent=1)
    for attempt in range(3):
        try:
            resp = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    temperature=0.3,
                    response_mime_type="application/json",
                ),
            )
            return parse_json(resp.text)
        except Exception as e:
            note(f"Gemini-Versuch {attempt + 1}/3 fehlgeschlagen: {e}")
            time.sleep(5 * (attempt + 1))
    return None


# ----------------------------------------------------------------------------
# Orders
# ----------------------------------------------------------------------------


def do_buy(trading, sym, amount, reason):
    amount = round(amount, 2)
    if not DRY_RUN:
        trading.submit_order(
            MarketOrderRequest(symbol=sym, notional=amount, side=OrderSide.BUY, time_in_force=TimeInForce.DAY)
        )
    TRADES.append({"zeit": datetime.now(timezone.utc).isoformat(timespec="seconds"), "aktion": "BUY",
                   "symbol": sym, "betrag_usd": amount, "grund": reason, "dry_run": DRY_RUN})
    note(f"{'[DRY] ' if DRY_RUN else ''}KAUF {sym}: {amount:.2f} USD - {reason}")


def do_sell(trading, sym, fraction, reason):
    if not DRY_RUN:
        if fraction >= 0.95:
            trading.close_position(sym)
        else:
            trading.close_position(sym, close_options=ClosePositionRequest(percentage=str(round(fraction * 100, 1))))
    TRADES.append({"zeit": datetime.now(timezone.utc).isoformat(timespec="seconds"), "aktion": "SELL",
                   "symbol": sym, "anteil": round(fraction, 2), "grund": reason, "dry_run": DRY_RUN})
    note(f"{'[DRY] ' if DRY_RUN else ''}VERKAUF {sym}: {fraction * 100:.0f} % - {reason}")


# ----------------------------------------------------------------------------
# Logging
# ----------------------------------------------------------------------------


def write_logs(today, equity, cash, positions, market_view, decisions):
    LOG_DIR.mkdir(exist_ok=True)
    lines = [f"# Bot-Lauf {today}", ""]
    lines.append(f"- Modus: {'DRY RUN (keine Orders)' if DRY_RUN else 'Alpaca Paper'}")
    lines.append(f"- Depotwert: {equity:.2f} USD | Cash: {cash:.2f} USD | Positionen: {len(positions)}")
    lines.append("")
    if positions:
        lines += ["## Positionen", "", "| Symbol | Sektor | Wert (USD) | P/L |", "|---|---|---|---|"]
        for s, p in sorted(positions.items(), key=lambda kv: -kv[1]["value"]):
            lines.append(f"| {s} | {sector_of(s)} | {p['value']:.2f} | {p['plpc'] * 100:+.1f} % |")
        lines.append("")
    if market_view:
        lines += ["## Marktlage (KI)", "", market_view, ""]
    if decisions:
        lines += ["## KI-Entscheidungen", ""]
        for d in decisions:
            lines.append(f"- **{d.get('aktion')} {d.get('symbol')}** (Konfidenz {d.get('konfidenz')}): {d.get('begruendung')}")
        lines.append("")
    lines += ["## Ablauf", ""] + [f"- {n}" for n in NOTES]
    (LOG_DIR / f"{today}.md").write_text("\n".join(lines), encoding="utf-8")

    try:
        history = json.loads(TRADE_LOG.read_text(encoding="utf-8"))
    except Exception:
        history = []
    history.extend(TRADES)
    TRADE_LOG.write_text(json.dumps(history, indent=1, ensure_ascii=False), encoding="utf-8")

    eq = LOG_DIR / "equity.csv"
    if not eq.exists():
        eq.write_text("datum,depotwert,cash,positionen\n", encoding="utf-8")
    with eq.open("a", encoding="utf-8") as f:
        f.write(f"{today},{equity:.2f},{cash:.2f},{len(positions)}\n")


# ----------------------------------------------------------------------------
# Hauptprogramm
# ----------------------------------------------------------------------------


def main():
    key = os.environ.get("ALPACA_API_KEY")
    secret = os.environ.get("ALPACA_SECRET_KEY")
    gem_key = os.environ.get("GEMINI_API_KEY")
    if not (key and secret and gem_key):
        sys.exit("Fehlende Umgebungsvariablen: ALPACA_API_KEY, ALPACA_SECRET_KEY, GEMINI_API_KEY")

    trading = TradingClient(key, secret, paper=True)  # IMMER Paper-Modus
    data_client = StockHistoricalDataClient(key, secret)
    news_client = NewsClient(key, secret)
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    state = load_state()

    account = trading.get_account()
    equity = sfloat(account.equity)
    account_cash = sfloat(account.cash)

    clock = trading.get_clock()
    if not clock.is_open and not FORCE_RUN:
        note("Boerse ist geschlossen - heute keine Aktion.")
        write_logs(today, equity, account_cash, {}, "", [])
        return

    # --- Depot einlesen ---
    positions = {}
    for p in trading.get_all_positions():
        positions[p.symbol] = {
            "qty": sfloat(p.qty),
            "value": sfloat(p.market_value),
            "entry": sfloat(p.avg_entry_price),
            "plpc": sfloat(p.unrealized_plpc),
            "price": sfloat(p.current_price),
        }
    invested = sum(p["value"] for p in positions.values())
    unrealized = sum(sfloat(p.unrealized_pl) for p in trading.get_all_positions())
    budget = min(equity, BUDGET_USD + unrealized)  # virtuelles Budget (Alpaca-Paper startet meist mit 100k)
    cash_avail = max(0.0, min(account_cash, budget - invested) - budget * CASH_RESERVE_PCT)
    max_pos_value = MAX_POSITION_PCT * budget
    sector_cap = MAX_SECTOR_PCT * budget
    note(f"Budget {budget:.2f} USD | investiert {invested:.2f} | frei fuer Kaeufe {cash_avail:.2f}")

    # State aufraeumen
    state["partial_tp"] = [s for s in state["partial_tp"] if s in positions]
    cutoff = (datetime.now(timezone.utc) - timedelta(days=REBUY_BLOCK_DAYS)).strftime("%Y-%m-%d")
    state["stopped_out"] = {s: d for s, d in state["stopped_out"].items() if d >= cutoff}

    sector_value = defaultdict(float)
    for s, p in positions.items():
        sector_value[sector_of(s)] += p["value"]

    def apply_sell(sym, frac):
        nonlocal cash_avail
        proceeds = positions[sym]["value"] * frac
        cash_avail += proceeds
        sector_value[sector_of(sym)] -= proceeds
        if frac >= 0.95:
            del positions[sym]
        else:
            positions[sym]["value"] -= proceeds

    # --- 1) Harte Risikoregeln (unabhaengig von der KI) ---
    for sym in list(positions):
        p = positions[sym]
        try:
            if p["plpc"] <= -STOP_LOSS_PCT:
                do_sell(trading, sym, 1.0, f"Stop-Loss ({p['plpc'] * 100:.1f} %)")
                state["stopped_out"][sym] = today
                apply_sell(sym, 1.0)
            elif p["plpc"] >= HARD_TAKE_PROFIT_PCT and sym not in state["partial_tp"]:
                do_sell(trading, sym, 0.5, f"Notbremse Teil-Gewinnmitnahme ({p['plpc'] * 100:.1f} %)")
                state["partial_tp"].append(sym)
                apply_sell(sym, 0.5)
        except Exception as e:
            note(f"Regel-Verkauf {sym} fehlgeschlagen: {e}")

    # --- 2) Kandidaten + Kennzahlen ---
    extra = build_universe(key, secret)
    all_symbols = sorted(set(UNIVERSE) | set(extra) | set(positions))
    try:
        indicators = fetch_indicators(data_client, all_symbols)
    except Exception as e:
        note(f"Kursdaten-Abruf fehlgeschlagen: {e}")
        indicators = {}
    # Dynamische Kandidaten nur mit Mindestpreis/Liquiditaet (IEX-Volumen ist klein -> niedrige Schwelle)
    for s in list(indicators):
        if s in extra and s not in positions:
            if indicators[s]["preis"] < 10 or indicators[s]["_dollar_vol"] < 1e6:
                del indicators[s]
    if not indicators:
        note("Keine Marktdaten - KI-Entscheidung wird uebersprungen.")
        save_state(state)
        write_logs(today, equity, account_cash, positions, "", [])
        return

    shortlist = pick_shortlist(indicators, [h for h in positions if h in indicators])
    fundamentals = {s: fetch_fundamentals(s) for s in shortlist}
    news = fetch_news(news_client, shortlist)

    candidates = []
    for s in shortlist:
        ind = {k: v for k, v in indicators[s].items() if not k.startswith("_")}
        candidates.append({
            "symbol": s,
            "sektor": sector_of(s),
            "im_depot": s in positions,
            "technik": ind,
            "fundamental": fundamentals.get(s, {}),
            "news": news.get(s, []),
        })

    portfolio = {
        "budget_usd": round(budget, 2),
        "frei_fuer_kaeufe_usd": round(cash_avail, 2),
        "max_pro_position_usd": round(max_pos_value, 2),
        "max_pro_sektor_usd": round(sector_cap, 2),
        "max_kaeufe_heute": MAX_BUYS_PER_DAY,
        "positionen": [
            {"symbol": s, "sektor": sector_of(s), "wert_usd": round(p["value"], 2),
             "einstand": round(p["entry"], 2), "gewinn_verlust_pct": round(p["plpc"] * 100, 1),
             "gewinnziel_erreicht_pruefen": p["plpc"] >= AI_REVIEW_PCT,
             "teilverkauf_schon_erfolgt": s in state["partial_tp"]}
            for s, p in positions.items()
        ],
        "sektor_exposure_usd": {k: round(v, 2) for k, v in sector_value.items() if v > 0},
        "gesperrt_nach_stop_loss": list(state["stopped_out"]),
    }

    # --- 3) KI-Entscheidung ---
    result = ask_gemini(gem_key, {"datum": today, "depot": portfolio, "kandidaten": candidates})
    market_view, decisions = "", []
    if result:
        market_view = str(result.get("marktlage", ""))
        decisions = [d for d in result.get("entscheidungen", []) if isinstance(d, dict)]
    else:
        note("Keine KI-Antwort - heute nur Risikoregeln, keine neuen Kaeufe.")

    allowed = set(shortlist)

    # --- 4) KI-Verkaeufe (zuerst, schafft Cash) ---
    for d in decisions:
        if str(d.get("aktion", "")).upper() != "SELL":
            continue
        sym = str(d.get("symbol", "")).upper()
        if sym not in positions:
            continue
        frac = max(0.1, min(1.0, sfloat(d.get("verkaufsanteil"), 1.0)))
        try:
            was_profit = positions[sym]["plpc"] >= AI_REVIEW_PCT
            do_sell(trading, sym, frac, f"KI: {d.get('begruendung', '')}")
            if was_profit and frac < 0.95 and sym not in state["partial_tp"]:
                state["partial_tp"].append(sym)  # KI hat Gewinn bereits mitgenommen
            apply_sell(sym, frac)
        except Exception as e:
            note(f"Verkauf {sym} fehlgeschlagen: {e}")

    # --- 5) KI-Kaeufe mit Sicherheitsnetz ---
    buys = [d for d in decisions if str(d.get("aktion", "")).upper() == "BUY"]
    buys.sort(key=lambda d: sfloat(d.get("konfidenz")), reverse=True)
    n_buys = 0
    for d in buys:
        sym = str(d.get("symbol", "")).upper()
        if n_buys >= MAX_BUYS_PER_DAY:
            note(f"Uebersprungen {sym}: Tageslimit fuer Kaeufe erreicht.")
            continue
        if sym not in allowed:
            note(f"Uebersprungen {sym}: nicht in der Kandidatenliste.")
            continue
        if sfloat(d.get("konfidenz")) < MIN_CONFIDENCE:
            note(f"Uebersprungen {sym}: Konfidenz zu niedrig.")
            continue
        if sym in state["stopped_out"]:
            note(f"Uebersprungen {sym}: nach Stop-Loss gesperrt.")
            continue
        if sym not in positions and len(positions) >= MAX_POSITIONS:
            note(f"Uebersprungen {sym}: maximale Positionsanzahl erreicht.")
            continue

        sec = sector_of(sym)
        amount = sfloat(d.get("betrag_usd"), DEFAULT_ORDER_USD)
        amount = min(amount,
                     max_pos_value - positions.get(sym, {}).get("value", 0.0),
                     sector_cap - sector_value[sec],
                     cash_avail)
        if amount < MIN_ORDER_USD:
            note(f"Uebersprungen {sym}: nach Limits (Position/Sektor/Cash) nur noch {max(amount, 0):.0f} USD moeglich.")
            continue
        try:
            asset = trading.get_asset(sym)
            if not (asset.tradable and asset.fractionable):
                note(f"Uebersprungen {sym}: nicht handelbar bzw. nicht stueckelbar.")
                continue
            do_buy(trading, sym, amount, f"KI: {d.get('begruendung', '')}")
        except Exception as e:
            note(f"Kauf {sym} fehlgeschlagen: {e}")
            continue
        n_buys += 1
        cash_avail -= amount
        sector_value[sec] += amount
        positions.setdefault(sym, {"qty": 0, "value": 0.0, "entry": 0, "plpc": 0.0, "price": 0})
        positions[sym]["value"] += amount

    if not TRADES:
        note("Heute keine Orders.")

    save_state(state)
    write_logs(today, equity, account_cash, positions, market_view, decisions)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # Fehler sichtbar im Actions-Log, aber nie mit halbem Zustand weitermachen
        print(f"FEHLER: {exc}", file=sys.stderr)
        raise
```[cite: 2]

---

### 2. GitHub-Workflow (`.github/workflows/daily.yml`)

Lege die Datei im Repository exakt unter dem Pfad **`.github/workflows/daily.yml`** an:

```yaml
name: Daily AI Paper Trade

on:
  schedule:
    # Mo–Fr um 16:00 UTC (US-Boerse ist Sommer wie Winter offen)
    - cron: "0 16 * * 1-5"
  workflow_dispatch:
    inputs:
      dry_run:
        description: "Dry Run (1 = keine Orders senden, 0 = Paper-Orders senden)"
        required: false
        default: "1"
        type: string
      force_run:
        description: "Auch bei geschlossener Boerse ausfuehren (1 oder 0)"
        required: false
        default: "0"
        type: string

permissions:
  contents: write

jobs:
  run-bot:
    runs-on: ubuntu-latest
    steps:
      - name: Repository auschecken
        uses: actions/checkout@v4

      - name: Python einrichten
        uses: actions/setup-python@v5
        with:
          python-version: "3.12"
          cache: "pip"

      - name: Abhaengigkeiten installieren
        run: pip install -r requirements.txt

      - name: Bot ausfuehren
        env:
          ALPACA_API_KEY: ${{ secrets.ALPACA_API_KEY }}
          ALPACA_SECRET_KEY: ${{ secrets.ALPACA_SECRET_KEY }}
          GEMINI_API_KEY: ${{ secrets.GEMINI_API_KEY }}
          BUDGET_USD: "1000"
          DRY_RUN: ${{ inputs.dry_run || '0' }}
          FORCE_RUN: ${{ inputs.force_run || '0' }}
        run: python bot.py

      - name: Logs und State ins Repository committen
        run: |
          git config user.name "github-actions[bot]"
          git config user.email "41898282+github-actions[bot]@users.noreply.github.com"
          git add logs/ state.json trade_log.json 2>/dev/null || true
          if ! git diff --staged --quiet; then
            git commit -m "chore: update paper trading logs & state ($(date -u +'%Y-%m-%d'))"
            git pull --rebase origin main
            git push
          fi
