"""Live Indian market data via yfinance (free, no key). Run `python -m desk.live` to refresh the snapshot.

Sources: Yahoo Finance prices/volume (NSE tickers end in .NS), Yahoo Finance company headlines, and Yahoo Finance
reported quarterly financials. Follow Yahoo's terms of use; data is for research and education only.
The snapshot in data/snapshot lets the app run offline (judging/demo) if the network is down."""
from __future__ import annotations
import json, os, sys, datetime as dt
import pandas as pd
from .schema import Doc

SNAP = os.path.join(os.path.dirname(__file__), "..", "data", "snapshot")

# code -> (Yahoo symbol, sector). Tickers that fail to download are skipped, so index changes never break the app.
UNIVERSE = {
 "HDFCBANK": ("HDFCBANK.NS", "Banking"), "ICICIBANK": ("ICICIBANK.NS", "Banking"), "SBIN": ("SBIN.NS", "Banking"),
 "KOTAKBANK": ("KOTAKBANK.NS", "Banking"), "AXISBANK": ("AXISBANK.NS", "Banking"), "INDUSINDBK": ("INDUSINDBK.NS", "Banking"),
 "BAJFINANCE": ("BAJFINANCE.NS", "Financials"), "BAJAJFINSV": ("BAJAJFINSV.NS", "Financials"), "SHRIRAMFIN": ("SHRIRAMFIN.NS", "Financials"),
 "HDFCLIFE": ("HDFCLIFE.NS", "Financials"), "SBILIFE": ("SBILIFE.NS", "Financials"),
 "TCS": ("TCS.NS", "IT"), "INFY": ("INFY.NS", "IT"), "HCLTECH": ("HCLTECH.NS", "IT"), "WIPRO": ("WIPRO.NS", "IT"), "TECHM": ("TECHM.NS", "IT"),
 "RELIANCE": ("RELIANCE.NS", "Energy"), "ONGC": ("ONGC.NS", "Energy"), "NTPC": ("NTPC.NS", "Energy"), "POWERGRID": ("POWERGRID.NS", "Energy"), "COALINDIA": ("COALINDIA.NS", "Energy"),
 "HINDUNILVR": ("HINDUNILVR.NS", "FMCG"), "ITC": ("ITC.NS", "FMCG"), "NESTLEIND": ("NESTLEIND.NS", "FMCG"), "TATACONSUMER": ("TATACONSUM.NS", "FMCG"),
 "MARUTI": ("MARUTI.NS", "Auto"), "MM": ("M&M.NS", "Auto"), "BAJAJ_AUTO": ("BAJAJ-AUTO.NS", "Auto"), "EICHERMOT": ("EICHERMOT.NS", "Auto"), "HEROMOTOCO": ("HEROMOTOCO.NS", "Auto"),
 "SUNPHARMA": ("SUNPHARMA.NS", "Pharma"), "CIPLA": ("CIPLA.NS", "Pharma"), "DRREDDY": ("DRREDDY.NS", "Pharma"), "APOLLOHOSP": ("APOLLOHOSP.NS", "Pharma"),
 "TATASTEEL": ("TATASTEEL.NS", "Metals"), "JSWSTEEL": ("JSWSTEEL.NS", "Metals"), "HINDALCO": ("HINDALCO.NS", "Metals"),
 "BHARTIARTL": ("BHARTIARTL.NS", "Telecom"),
 "LT": ("LT.NS", "Industrials"), "ADANIPORTS": ("ADANIPORTS.NS", "Industrials"), "ADANIENT": ("ADANIENT.NS", "Industrials"), "BEL": ("BEL.NS", "Industrials"),
 "ULTRACEMCO": ("ULTRACEMCO.NS", "Materials"), "GRASIM": ("GRASIM.NS", "Materials"), "ASIANPAINT": ("ASIANPAINT.NS", "Materials"),
 "TITAN": ("TITAN.NS", "Consumer"), "TRENT": ("TRENT.NS", "Consumer"),
}

def _news_items(t) -> list[dict]:
    try: return list(t.news or [])
    except Exception: return []

def _norm_news(item: dict) -> tuple[str, str, str] | None:
    """Handles both yfinance news layouts. Returns (title+summary, publisher, iso date)."""
    c = item.get("content") if isinstance(item.get("content"), dict) else item
    title = (c.get("title") or "").strip()
    if not title: return None
    body = (c.get("summary") or "").strip()
    pub = c.get("provider", {}).get("displayName") if isinstance(c.get("provider"), dict) else c.get("publisher")
    when = c.get("pubDate") or c.get("providerPublishTime")
    if isinstance(when, (int, float)): when = dt.datetime.fromtimestamp(when, dt.timezone.utc).isoformat()
    return (f"{title}. {body}".strip(), pub or "Yahoo Finance", str(when or "")[:10])

def _results_docs(code: str, t) -> list[Doc]:
    docs = []
    try: q = t.quarterly_income_stmt
    except Exception: return docs
    if q is None or getattr(q, "empty", True) or "Total Revenue" not in q.index: return docs
    rev = q.loc["Total Revenue"].dropna().sort_index()
    ni = q.loc["Net Income"].dropna().sort_index() if "Net Income" in q.index else pd.Series(dtype=float)
    for i, (when, r) in enumerate(rev.items()):
        if r <= 0: continue
        prev = rev.iloc[i - 4] if i >= 4 else (rev.iloc[i - 1] if i >= 1 else None)
        basis = "year on year" if i >= 4 else "from the previous quarter"
        g = f"Revenue {'grew' if prev is not None and r >= prev else 'declined'} {abs((r / prev - 1) * 100):.1f}% {basis}. " if prev else ""
        n = f"Net income was Rs {ni[when] / 1e7:.0f} crore. " if when in ni.index else ""
        d = pd.Timestamp(when).strftime("%Y-%m-%d")
        docs.append(Doc(f"{code}-FIN-{d}", code, "results", d, "Company financials (Yahoo Finance)",
                        f"{code} reported results for the quarter ended {d}. Total revenue was Rs {r / 1e7:.0f} crore. {g}{n}".strip()))
    return docs

def fetch(period: str = "2y") -> dict:
    import yfinance as yf
    syms = {c: v[0] for c, v in UNIVERSE.items()}
    raw = yf.download(list(syms.values()), period=period, auto_adjust=True, progress=False, group_by="column", threads=True)
    close, vol = raw["Close"], raw["Volume"]
    for sym in [v for v in syms.values() if v not in close.columns or close[v].notna().sum() < 250]:   # retry misses one by one (cache lock on threaded download)
        try:
            one = yf.download(sym, period=period, auto_adjust=True, progress=False, threads=False)
            if len(one) >= 250:
                cl = one["Close"].squeeze(); vl = one["Volume"].squeeze()
                close[sym] = cl; vol[sym] = vl
        except Exception: pass
    inv = {v: k for k, v in syms.items()}
    close = close.rename(columns=inv).ffill(limit=5); vol = vol.rename(columns=inv).fillna(0)
    keep = [c for c in close.columns if close[c].notna().sum() >= 250]
    close, vol = close[keep].dropna(how="any"), vol[keep].loc[close[keep].dropna(how="any").index]
    close.index = close.index.strftime("%Y-%m-%d"); vol.index = close.index
    docs: list[Doc] = []
    for c in keep:
        t = yf.Ticker(syms[c]); docs += _results_docs(c, t)
        for k, it in enumerate(_news_items(t)[:8]):
            n = _norm_news(it)
            if n: docs.append(Doc(f"{c}-NEWS-{k}", c, "news", n[2] or close.index[-1], n[1], n[0]))
    src = f"Yahoo Finance via yfinance, fetched {dt.date.today().isoformat()}"
    if os.getenv("DESK_NSE", "1") != "0":
        from . import nse
        n = nse.fetch(keep)
        if n: docs += n; src += f"; NSE corporate announcements ({len(n)} filings)"
    return {"prices": close, "volume": vol, "sector": {c: UNIVERSE[c][1] for c in keep}, "docs": docs,
            "synthetic": False, "source": src}

def save(data: dict, path: str = SNAP) -> None:
    os.makedirs(path, exist_ok=True)
    data["prices"].to_csv(os.path.join(path, "prices.csv")); data["volume"].to_csv(os.path.join(path, "volume.csv"))
    json.dump({"sector": data["sector"], "source": data["source"],
               "docs": [d.__dict__ | {"meta": d.meta} for d in data["docs"]]}, open(os.path.join(path, "docs.json"), "w"))

def load_snapshot(path: str = SNAP) -> dict | None:
    f = os.path.join(path, "docs.json")
    if not os.path.exists(f): return None
    m = json.load(open(f))
    p = pd.read_csv(os.path.join(path, "prices.csv"), index_col=0); v = pd.read_csv(os.path.join(path, "volume.csv"), index_col=0)
    return {"prices": p, "volume": v, "sector": m["sector"], "docs": [Doc(**d) for d in m["docs"]],
            "synthetic": False, "source": m["source"] + " (snapshot)"}

if __name__ == "__main__":
    d = fetch(); save(d)
    print(f"saved {d['prices'].shape[1]} companies, {len(d['prices'])} days to {os.path.abspath(SNAP)}; {len(d['docs'])} documents; as of {d['prices'].index[-1]}")
