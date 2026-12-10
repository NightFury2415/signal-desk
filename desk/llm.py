"""Provider-agnostic LLM client. Optional: every agent has a deterministic offline fallback, and every
LLM output is re-verified by code (citations) so a weak or hostile model cannot inject unsupported claims.
Env: ANTHROPIC_API_KEY (default model claude-sonnet-5-5) or OPENAI_API_KEY (+ OPENAI_BASE_URL). DESK_MODEL overrides."""
from __future__ import annotations
import os, json, re, time, httpx

def provider() -> str | None:
    if os.getenv("ANTHROPIC_API_KEY"): return "anthropic"
    if os.getenv("OPENAI_API_KEY"): return "openai"
    return None

def model_name() -> str:
    return os.getenv("DESK_MODEL") or ("claude-sonnet-5-5" if provider() == "anthropic" else "gpt-4o-mini")

STATE = {"error": None}
_COOL = {"until": 0.0}          # circuit breaker: after a 429 (quota / rate limit) stop hammering the provider for a short while
COOLDOWN = float(os.getenv("DESK_LLM_COOLDOWN", "25"))

def short_error() -> str:
    e = STATE["error"] or "unavailable"
    m = re.match(r"HTTP (\d+)", e)
    return {"429": "rate-limited"}.get(m.group(1), f"HTTP {m.group(1)}") if m else e.split(":")[0][:40]

def _gemini() -> bool:
    return "generativelanguage.googleapis.com" in os.getenv("OPENAI_BASE_URL", "")

def complete(system: str, user: str, max_tokens: int = 3000, timeout: float = float(os.getenv("DESK_LLM_TIMEOUT", "25"))) -> str | None:
    p = provider(); STATE["error"] = None
    if not p: return None
    if time.time() < _COOL["until"]: STATE["error"] = "HTTP 429: cooling down after a rate limit"; return None
    try:
        if p == "anthropic":
            r = httpx.post("https://api.anthropic.com/v1/messages", timeout=timeout,
                headers={"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01"},
                json={"model": model_name(), "max_tokens": max_tokens, "system": system,
                      "messages": [{"role": "user", "content": user}]})
            r.raise_for_status(); return "".join(b.get("text", "") for b in r.json()["content"])
        base = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
        body = {"model": model_name(), "max_tokens": max_tokens,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        hdr = {"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"}
        if _gemini(): body["reasoning_effort"] = "low"          # 2.5 models spend hidden tokens thinking; keep it cheap
        r = httpx.post(f"{base}/chat/completions", timeout=timeout, headers=hdr, json=body)
        if r.status_code == 400 and "reasoning_effort" in body:    # model/endpoint does not accept it: retry plain
            body.pop("reasoning_effort"); r = httpx.post(f"{base}/chat/completions", timeout=timeout, headers=hdr, json=body)
        r.raise_for_status()
        out = r.json()["choices"][0]["message"].get("content")
        if not out: STATE["error"] = "model returned empty content"
        return out
    except httpx.HTTPStatusError as e:
        STATE["error"] = f"HTTP {e.response.status_code}: {e.response.text[:200]}"
        if e.response.status_code == 429: _COOL["until"] = time.time() + COOLDOWN
    except Exception as e:
        STATE["error"] = f"{type(e).__name__}: {str(e)[:200]}"
    return None            # any failure -> caller falls back to offline logic

def complete_json(system: str, user: str, **kw):
    out = complete(system, user, **kw)
    if not out: return None
    m = re.search(r"(\{.*\}|\[.*\])", out, re.S)
    try: return json.loads(m.group(1)) if m else None
    except Exception:
        STATE["error"] = "could not parse model output as JSON"; return None
