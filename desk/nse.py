"""Official exchange announcements from NSE (best effort, optional).

NSE's website API needs a browser-like session (cookies from the home page) and can refuse or change without notice, so every
failure here is non-fatal: the desk simply keeps using the Yahoo Finance documents. Announcements are filed by the companies with
the exchange, so they are tagged 'Exchange filing' (trust tier 1.0) and are citable. Use for research and education; follow NSE terms."""
from __future__ import annotations
import datetime as dt, time
from .schema import Doc

BASE = "https://www.nseindia.com"
HEADERS = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 Safari/605.1.15",
           "Accept": "application/json,text/plain,*/*", "Accept-Language": "en-US,en;q=0.9", "Referer": BASE + "/"}

def parse(code: str, rows: list[dict], limit: int = 6) -> list[Doc]:
    out, seen = [], set()
    for r in rows:
        desc = (r.get("desc") or "").strip(); body = (r.get("attchmntText") or r.get("sm_name") or "").strip()
        when = str(r.get("an_dt") or r.get("sort_date") or "")[:11].strip()
        try: iso = dt.datetime.strptime(when, "%d-%b-%Y").date().isoformat()
        except ValueError: iso = str(r.get("sort_date") or "")[:10]
        if not desc or len(iso) != 10: continue
        text = f"{code} filed an announcement with NSE: {desc}. {body}".strip()
        if text in seen: continue
        seen.add(text)
        out.append(Doc(f"{code}-NSE-{len(out)}", code, "filing", iso, "Exchange filing", text[:900], {"url": r.get("attchmntFile", "")}))
        if len(out) >= limit: break
    return out

def fetch(codes: list[str], pause: float = 0.4) -> list[Doc]:
    import httpx
    docs: list[Doc] = []; t0 = time.time(); fails = 0
    try:
        with httpx.Client(headers=HEADERS, timeout=8, follow_redirects=True) as c:
            c.get(BASE)                                              # session cookies
            for code in codes:
                if time.time() - t0 > 90 or fails >= 4: print("NSE: stopping early (time budget or repeated refusals)"); break
                try:
                    sym = {"BAJAJ_AUTO": "BAJAJ-AUTO", "MM": "M&M"}.get(code, code)
                    r = c.get(f"{BASE}/api/corporate-announcements", params={"index": "equities", "symbol": sym})
                    if r.status_code == 200: docs += parse(code, r.json()); fails = 0
                    else: fails += 1
                except Exception: fails += 1
                time.sleep(pause)
    except Exception as e:
        print("NSE announcements unavailable, continuing without them:", e)
    return docs
