"""Citation verifier: no claim survives unless its quote literally appears in the cited document
and every number in the claim appears in that quote. This is what makes 'cites everything' real."""
from __future__ import annotations
import re
from dataclasses import dataclass
from .schema import Claim
from .store import DocStore

_num = re.compile(r"\d[\d,]*\.?\d*")
def _norm(s: str) -> str: return re.sub(r"\s+", " ", s.replace("’", "'").replace("“", '"').replace("”", '"')).strip().lower()
def _nums(s: str) -> set[str]: return {n.replace(",", "").rstrip(".") for n in _num.findall(s)}

@dataclass
class Check:
    claim: Claim
    ok: bool
    reason: str

def verify(claim: Claim, store: DocStore, blocked: set[str] | None = None) -> Check:
    d = store.get(claim.doc_id)
    if d is None: return Check(claim, False, "document does not exist")
    if blocked and claim.doc_id in blocked: return Check(claim, False, "document quarantined/rejected")
    if len(claim.quote.strip()) < 12: return Check(claim, False, "quote too short to be evidence")
    if _norm(claim.quote) not in _norm(d.text): return Check(claim, False, "quote not found verbatim in document")
    missing = _nums(claim.text) - _nums(claim.quote)
    if missing: return Check(claim, False, f"numbers not supported by quote: {sorted(missing)}")
    return Check(claim, True, "verified")

def verify_all(claims: list[Claim], store: DocStore, blocked: set[str] | None = None):
    checks = [verify(c, store, blocked) for c in claims]
    kept = [c.claim for c in checks if c.ok]
    faith = len(kept) / len(checks) if checks else 1.0
    return kept, checks, faith
