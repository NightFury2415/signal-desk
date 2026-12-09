"""Live-data adapter tests with fake yfinance objects (no network)."""
import pandas as pd, numpy as np
from desk import live
from desk.pipeline import Desk
from desk.api import shock_presets

def test_news_normaliser_handles_both_yfinance_layouts():
    new = {"content": {"title": "Infosys wins deal", "summary": "Large contract.", "pubDate": "2026-12-08T10:00:00Z", "provider": {"displayName": "Reuters"}}}
    old = {"title": "TCS results", "publisher": "Mint", "providerPublishTime": 1765180800}
    assert live._norm_news(new)[1:] == ("Reuters", "2026-12-08")
    assert live._norm_news(old)[1] == "Mint" and live._norm_news({"title": ""}) is None

class FakeTicker:
    quarterly_income_stmt = pd.DataFrame({pd.Timestamp(f"2025-{m:02d}-30"): {"Total Revenue": r * 1e7, "Net Income": r * 1e6}
        for m, r in [(3, 100), (6, 110), (9, 120)]})
    news = []

def test_results_docs_are_numeric_and_citable():
    docs = live._results_docs("TCS", FakeTicker())
    assert len(docs) == 3 and docs[-1].kind == "results" and "Revenue grew" in docs[-1].text and "Rs 120 crore" in docs[-1].text

def test_snapshot_roundtrip_and_desk_runs_on_it(tmp_path):
    rng = np.random.default_rng(1); idx = pd.bdate_range("2024-06-01", periods=400).strftime("%Y-%m-%d")
    codes = ["HDFCBANK", "INFY", "TCS", "SBIN", "ITC", "LT", "MARUTI", "SUNPHARMA"]
    P = pd.DataFrame(100 * np.cumprod(1 + rng.normal(0, .01, (400, 8)), 0), index=idx, columns=codes)
    V = pd.DataFrame(rng.lognormal(12, .3, (400, 8)), index=idx, columns=codes)
    sec = dict(zip(codes, ["Banking", "IT", "IT", "Banking", "FMCG", "Industrials", "Auto", "Pharma"]))
    live.save({"prices": P, "volume": V, "sector": sec, "docs": live._results_docs("TCS", FakeTicker()), "source": "test"}, str(tmp_path))
    snap = live.load_snapshot(str(tmp_path))
    assert snap["source"].endswith("(snapshot)") and not snap["synthetic"]
    d = Desk(snap); o = d.overview()
    assert o["data_source"] and o["portfolio"] and abs(sum(x["weight"] for x in o["portfolio"]) + o["portfolio_meta"]["cash"] - 1) < 1e-6

def test_shock_presets_target_loaded_universe():
    from desk.api import desk
    s = shock_presets()
    assert s["fake"]["company"] in desk().sector and s["poison"]["company"] in desk().sector

def test_nse_announcement_parser_and_failure_is_nonfatal():
    from desk import nse
    rows = [{"desc": "Financial Results", "attchmntText": "Outcome of board meeting: revenue up 8%", "an_dt": "05-Dec-2026 18:30:00", "attchmntFile": "x.pdf"},
            {"desc": "Financial Results", "attchmntText": "Outcome of board meeting: revenue up 8%", "an_dt": "05-Dec-2026 18:30:00"},
            {"desc": "", "an_dt": "bad"}]
    docs = nse.parse("INFY", rows)
    assert len(docs) == 1 and docs[0].kind == "filing" and docs[0].date == "2026-12-05" and "revenue up 8%" in docs[0].text

def test_language_endpoint_validation_and_fallback():
    from fastapi.testclient import TestClient
    from desk.api import app
    c = TestClient(app); code = c.get("/api/companies").json()["companies"][0]["code"]
    assert c.get(f"/api/company/{code}?llm=false&lang=xx").status_code == 400
    assert c.get(f"/api/company/{code}?llm=false&lang=hi").json()["language"] == "en"     # no LLM: honest English fallback
