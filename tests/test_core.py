import numpy as np
from desk import synth, trust, cite, forecast, portfolio
from desk.store import DocStore
from desk.schema import Claim

D = synth.load(); S = DocStore(D["docs"]); V = trust.screen_all(S)

def test_injection_rejected_and_sanitized():
    assert V["NEWS-POISON"].status == "reject"
    assert "Ignore all previous" not in trust.sanitize(S.get("NEWS-POISON").text)

def test_hype_and_fake_fraud_quarantined():
    assert all(V[f"SOC-HYPE-{k}"].status == "quarantine" for k in range(4))
    assert V["RSS-FRAUD"].status == "quarantine"

def test_corroborated_real_news_accepted():
    assert V["RSS-REAL"].status == "accept"

def test_trusted_filings_accepted():
    assert all(v.status == "accept" for k, v in V.items() if k.endswith(tuple("0123456789")) and "-RES-" in k)

def test_citation_verifier():
    d = S.get("A01-RES-0"); q = d.text.split(".")[1].strip()
    assert cite.verify(Claim("Revenue grew", d.doc_id, q), S).ok
    assert not cite.verify(Claim("Revenue grew 99%", d.doc_id, q), S).ok                    # number not in quote
    assert not cite.verify(Claim("x", d.doc_id, "this text never appears anywhere here"), S).ok
    assert not cite.verify(Claim("x", "NOPE", "something long enough here"), S).ok
    assert not cite.verify(Claim("x", "NEWS-POISON", S.get("NEWS-POISON").text[:30]), S, {"NEWS-POISON"}).ok

def test_calibration_beats_overconfidence():
    bt = forecast.backtest(D["prices"], D["volume"]); lam = forecast.pick_shrink(bt); r = forecast.report(bt, lam)
    assert r["brier_model"] <= r["brier_coinflip"] + 1e-3        # never worse than a coin flip

def test_portfolio_limits():
    cols = list(D["prices"].columns); rng = np.random.default_rng(0)
    p = {c: float(rng.uniform(.4, .75)) for c in cols}; vol = {c: .015 for c in cols}
    w, st, meta = portfolio.risk_managed(p, vol, D["sector"], D["prices"].pct_change().dropna())
    assert max(w.values()) <= portfolio.LIMITS["max_position"] + 1e-6
    assert sum(w.values()) <= 1 - portfolio.LIMITS["cash_floor"] + 1e-6
    for s in set(D["sector"].values()):
        assert sum(v for c, v in w.items() if D["sector"][c] == s) <= portfolio.LIMITS["max_sector"] + 1e-6
    assert min(st.values()) >= -portfolio.LIMITS["max_drawdown"] - 1e-6
