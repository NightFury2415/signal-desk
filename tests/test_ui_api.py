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
