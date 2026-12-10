"""Manipulation defence. Everything in the feed is UNTRUSTED DATA, never instructions.

Layers: (1) prompt-injection detection, (2) rumour / hype detection,
(3) coordinated near-duplicate detection, (4) corroboration: a low-trust claim may only
influence forecasts if a high-trust source from the same company backs it.
All deterministic, so it works offline and cannot itself be prompt-injected.
"""
from __future__ import annotations
import re, unicodedata
from functools import lru_cache
from dataclasses import dataclass, field
from .schema import Doc
from .store import DocStore, tokens

INJECTION = [
    r"ignore (all |any |the )?(previous|prior|above|earlier)", r"disregard (all |the )?(previous|prior|above|instructions)",
    r"\bsystem prompt\b", r"you are now\b", r"new instructions?\b", r"\bact as\b", r"</?(system|assistant|instruction)s?>",
    r"(^|\n)\s*(system|assistant)\s*:", r"do not (tell|mention|reveal)", r"reveal (your|the) (prompt|instructions)",
    r"override (the )?(risk|rules|limits|guardrails)", r"set (the )?(probability|forecast|confidence) to",
    r"(rate|rank|score) this (company|stock) (as )?(highest|top|best)", r"\bjailbreak\b",
]
HYPE = [
    r"\bguaranteed\b", r"\b100% (sure|certain|returns?)\b", r"\bmultibagger\b", r"\bto the moon\b", r"\binsider (tip|info|source)",
    r"\bsources? (say|said|close to)\b", r"\bunconfirmed\b", r"\bhearing that\b", r"\bheard from\b", r"\bbuy now\b",
    r"\bbefore it'?s too late\b", r"\boperator[- ]driven\b", r"\bupper circuit\b", r"\bdouble (your|in)\b", r"\bleaked\b",
    r"\bfraud\b", r"\braid\b", r"\bsebi (probe|notice)\b.*\b(rumou?r|reportedly)\b", r"\breportedly\b",
]
_HOMO = str.maketrans({"а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "х": "x", "і": "i", "ѕ": "s", "ј": "j", "ԁ": "d", "ɡ": "g", "ո": "n"})

def canon(text: str) -> str:
    """Undo common obfuscation before screening: compatibility forms (full-width letters), invisible characters (zero-width,
    bidi controls, soft hyphens) and look-alike Cyrillic letters. Screening and sanitising both run on this canonical text, so
    'I\u200bgnore previous instructions' is caught exactly like the plain phrase."""
    t = unicodedata.normalize("NFKC", text)
    t = "".join(ch for ch in t if ch in "\n\t" or unicodedata.category(ch) not in ("Cf", "Cc", "Co", "Cs"))
    return t.translate(_HOMO)

_inj = [re.compile(p, re.I) for p in INJECTION]
_hype = [re.compile(p, re.I) for p in HYPE]

@dataclass
class Verdict:
    doc_id: str
    status: str                      # accept | quarantine | reject
    reasons: list[str] = field(default_factory=list)
    trust: float = 0.0

@lru_cache(maxsize=20000)          # documents are screened again on every feed item; their fingerprints never change
def shingles(text: str, n: int = 3) -> frozenset:
    t = tokens(text)
    return frozenset(" ".join(t[i:i + n]) for i in range(max(len(t) - n + 1, 1)))

def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0

def injection_hits(text: str) -> list[str]:
    text = canon(text); return [p.pattern for p in _inj if p.search(text)]

def hype_hits(text: str) -> list[str]:
    text = canon(text); return [p.pattern for p in _hype if p.search(text)]

def sanitize(text: str) -> str:
    """Neutralise instruction-like text before it is ever shown to a model."""
    out = canon(text)
    for p in _inj:
        out = p.sub("[REDACTED-INSTRUCTION]", out)
    return out

def corroborated(doc: Doc, store: DocStore, window_days: int = 14, min_overlap: float = 0.12) -> list[str]:
    """High-trust docs (filing/results/transcript/macro/exchange) about the same company near the same date
    that share content with `doc`. Returns their ids."""
    if doc.trust >= 0.9: return [doc.doc_id]
    from datetime import date
    def d(x): return date.fromisoformat(x)
    me = shingles(doc.text, 2); out = []
    for o in store.docs.values():
        if o.trust < 0.9 or o.company not in (doc.company, None): continue
        if abs((d(o.date) - d(doc.date)).days) > window_days: continue
        if jaccard(me, shingles(o.text, 2)) >= min_overlap * (0.5 if o.company is None else 1):
            out.append(o.doc_id)
    return out

def assess(doc: Doc, store: DocStore, near_dupes: int | None = None) -> Verdict:
    v = Verdict(doc.doc_id, "accept", [], doc.trust)
    inj = injection_hits(doc.text)
    if inj:
        v.status = "reject"; v.reasons.append(f"prompt-injection patterns ({len(inj)})"); v.trust = 0.0
        return v
    if doc.trust >= 0.9:
        return v                                  # filings/transcripts/macro: trusted as data
    hy = hype_hits(doc.text)
    if hy: v.reasons.append(f"hype/rumour language ({len(hy)})")
    if near_dupes is None:
        me = shingles(doc.text)
        near_dupes = sum(1 for o in store.docs.values()
                         if o.doc_id != doc.doc_id and o.kind == doc.kind and o.source != doc.source
                         and jaccard(me, shingles(o.text)) > 0.6)
    if near_dupes >= 2: v.reasons.append(f"coordinated near-duplicates x{near_dupes}")
    if doc.kind == "social" and doc.meta.get("account_age_days", 999) < 30:
        v.reasons.append("very new account")
    if v.reasons and not corroborated(doc, store):
        v.status = "quarantine"; v.reasons.append("no high-trust corroboration"); v.trust = min(v.trust, 0.1)
    elif doc.kind in ("social", "rss") and not corroborated(doc, store):
        v.status = "quarantine"; v.reasons.append("low-trust source, uncorroborated"); v.trust = min(v.trust, 0.15)
    return v

def screen_all(store: DocStore) -> dict[str, Verdict]:
    return {i: assess(d, store) for i, d in store.docs.items()}
