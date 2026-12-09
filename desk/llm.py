"""Provider-agnostic LLM client. Optional: every agent has a deterministic offline fallback, and every
LLM output is re-verified by code (citations) so a weak or hostile model cannot inject unsupported claims.
Env: ANTHROPIC_API_KEY (default model claude-sonnet-5-5) or OPENAI_API_KEY (+ OPENAI_BASE_URL). DESK_MODEL overrides."""
from __future__ import annotations
import os, json, re, httpx

def provider() -> str | None:
    if os.getenv("ANTHROPIC_API_KEY"): return "anthropic"
    if os.getenv("OPENAI_API_KEY"): return "openai"
    return None

def model_name() -> str:
    return os.getenv("DESK_MODEL") or ("claude-sonnet-5-5" if provider() == "anthropic" else "gpt-4o-mini")

def complete(system: str, user: str, max_tokens: int = 900, timeout: float = 40.0) -> str | None:
    p = provider()
    if not p: return None
    try:
        if p == "anthropic":
            r = httpx.post("https://api.anthropic.com/v1/messages", timeout=timeout,
                headers={"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01"},
                json={"model": model_name(), "max_tokens": max_tokens, "system": system,
                      "messages": [{"role": "user", "content": user}]})
            r.raise_for_status(); return "".join(b.get("text", "") for b in r.json()["content"])
        base = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
        r = httpx.post(f"{base}/chat/completions", timeout=timeout, headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"},
            json={"model": model_name(), "max_tokens": max_tokens,
                  "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
        r.raise_for_status(); return r.json()["choices"][0]["message"]["content"]
    except Exception:
        return None            # any failure -> caller falls back to offline logic

def complete_json(system: str, user: str, **kw):
    out = complete(system, user, **kw)
    if not out: return None
    m = re.search(r"(\{.*\}|\[.*\])", out, re.S)
    try: return json.loads(m.group(1)) if m else None
    except Exception: return None
