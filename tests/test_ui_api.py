"""UI accessibility smoke checks and API input validation."""
import os, re
from html.parser import HTMLParser
from fastapi.testclient import TestClient
from desk.api import app

HTML = open(os.path.join(os.path.dirname(__file__), "..", "web", "index.html"), encoding="utf-8").read()
client = TestClient(app)

class _P(HTMLParser):
    def __init__(self):
        super().__init__(); self.controls = []; self.label_for = set(); self.wrapped = 0; self.stack = []
    def handle_starttag(self, t, a):
        a = dict(a)
        if t == "label":
            self.stack.append("label")
            if a.get("for"): self.label_for.add(a["for"])
        if t in ("input", "select", "textarea"):
            self.controls.append((a.get("id"), a.get("aria-label"), "label" in self.stack))
    def handle_endtag(self, t):
        if t == "label" and self.stack: self.stack.pop()

def test_lang_and_landmarks():
    assert '<html lang="en"' in HTML and 'id="main"' in HTML and "Skip to main content" in HTML

def test_every_form_control_is_labelled():
    p = _P(); p.feed(HTML)
    assert p.controls
    for cid, aria, wrapped in p.controls:
        assert wrapped or aria or cid in p.label_for, f"unlabelled control: {cid}"

def test_tables_have_header_scope_and_buttons_have_type():
    assert "<th>" not in HTML
    assert not re.search(r"<button(?![^>]*type=)", HTML)
    assert ":focus-visible" in HTML

def test_dynamic_regions_announce_updates_and_errors():
    assert HTML.count('aria-live="polite"') >= 2 and 'role="alert"' in HTML

def test_unknown_company_is_404():
    assert client.get("/api/company/NOPE").status_code == 404
    assert client.post("/api/feed", json={"kind": "news", "source": "x", "text": "hello world", "company": "NOPE"}).status_code == 404

def test_feed_input_validation():
    assert client.post("/api/feed", json={"text": "hi"}).status_code == 422            # too short
    assert client.post("/api/feed", json={"text": "x" * 5000}).status_code == 422      # too long

def test_html_escaping_of_untrusted_text_in_ui_code():
    assert "esc(q.preview)" in HTML and "esc(c.text)" in HTML                         # untrusted text is escaped before innerHTML

def test_security_headers_and_debug_endpoint_off_by_default():
    r = client.get("/api/overview")
    assert r.headers["X-Content-Type-Options"] == "nosniff" and "default-src 'self'" in r.headers["Content-Security-Policy"]
    assert r.headers["X-Frame-Options"] == "DENY"
    assert client.get("/api/llm_check").status_code == 404

def test_rate_limit_on_feed(monkeypatch):
    import desk.api as api
    api._HITS.clear(); monkeypatch.setattr(api, "LIMIT", 3)
    codes = [client.post("/api/feed", json={"text": "routine headline text", "kind": "news", "source": "x"}).status_code for _ in range(5)]
    assert codes[:3] == [200, 200, 200] and codes[3:] == [429, 429]
    api._HITS.clear()

def test_concurrent_feed_and_reads_never_fail():
    """Regression: judges add feed items while others browse. Shared desk state must be lock-protected (was a 500)."""
    import concurrent.futures as cf, desk.api as api
    api._HITS.clear(); api.LIMIT = 10_000
    shocks = client.get("/api/shocks").json()
    def post(i): return client.post("/api/feed", json=list(shocks.values())[i % 3]).status_code
    def read(i): return client.get("/api/overview").status_code
    with cf.ThreadPoolExecutor(8) as ex:
        res = [f.result() for f in [ex.submit(post, i) for i in range(12)] + [ex.submit(read, i) for i in range(12)]]
    api.LIMIT = 30; api._HITS.clear()
    assert set(res) == {200}


import desk.api as api


def _fake_llm(monkeypatch, delay):
    """Pretend an LLM is configured; every model call takes `delay` seconds and returns no claims."""
    import time as _t
    from desk import llm
    calls = {"n": 0}
    def slow_json(system, user, **kw):
        calls["n"] += 1; _t.sleep(delay); return {"claims": []}
    monkeypatch.setattr(llm, "provider", lambda: "openai")
    monkeypatch.setattr(llm, "complete_json", slow_json)
    monkeypatch.setattr(llm, "complete", lambda *a, **k: None)
    api._EV.clear(); api._RESP.clear(); api._INFLIGHT.clear()
    return calls

def test_llm_analysis_runs_agents_in_parallel_and_is_cached(monkeypatch):
    import time
    calls = _fake_llm(monkeypatch, 0.4)
    code = next(iter(api.desk().sector))
    t = time.time(); r = client.get(f"/api/company/{code}"); took = time.time() - t
    assert r.status_code == 200 and calls["n"] == 3 and took < 1.0      # 3 x 0.4s side by side, not one after another
    t = time.time(); r2 = client.get(f"/api/company/{code}"); assert calls["n"] == 3 and time.time() - t < 0.2     # served from cache
    assert r2.json()["debate"]["bull"]["source"] == "llm"

def test_slow_llm_degrades_fast_and_never_blocks_other_requests(monkeypatch):
    import time, concurrent.futures as cf
    calls = _fake_llm(monkeypatch, 1.5)
    monkeypatch.setattr(api, "BUDGET", 0.3)
    code = list(api.desk().sector)[1]
    with cf.ThreadPoolExecutor(2) as ex:
        slow = ex.submit(client.get, f"/api/company/{code}")
        time.sleep(0.1); t = time.time(); ov = client.get("/api/overview"); ov_took = time.time() - t
        r = slow.result()
    assert ov.status_code == 200 and ov_took < 1.0                       # the dashboard is not stuck behind a slow model
    assert r.status_code == 200 and "notice" in r.json() and r.json()["debate"]["bull"]["source"] == "rules"
    time.sleep(2.0)                                                      # the background run finishes and is cached for next time
    r3 = client.get(f"/api/company/{code}"); assert r3.status_code == 200 and "notice" not in r3.json()
    api._EV.clear(); api._RESP.clear()


def test_rate_limited_llm_degrades_with_notice_and_cools_down(monkeypatch):
    import httpx, time as _t
    from desk import llm
    calls = {"n": 0}
    class R429:
        status_code = 429; text = "quota"
        def raise_for_status(self): raise httpx.HTTPStatusError("429", request=None, response=self)
    def post(*a, **k): calls["n"] += 1; return R429()
    monkeypatch.setattr(llm, "provider", lambda: "openai"); monkeypatch.setattr(httpx, "post", post)
    monkeypatch.setitem(llm._COOL, "until", 0.0); monkeypatch.setenv("OPENAI_API_KEY", "x")
    api._EV.clear(); api._RESP.clear(); api._INFLIGHT.clear()
    code = list(api.desk().sector)[2]
    r = client.get(f"/api/company/{code}"); j = r.json()
    assert r.status_code == 200 and "rate-limited" in j["debate"]["bull"]["source"] and "rate-limited" in j["notice"]
    assert "quota" not in j["debate"]["bull"]["source"]                  # provider error text is never shown to users
    n = calls["n"]; client.get(f"/api/company/{code}"); assert calls["n"] == n   # cooling down: no further provider calls
    llm._COOL["until"] = 0.0; api._EV.clear(); api._RESP.clear()
