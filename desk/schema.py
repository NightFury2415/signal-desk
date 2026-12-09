"""Canonical internal data model. Real-dataset adapters in data.py map into this."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional

# Source trust tiers: higher = harder to fake. Used for corroboration rules.
SOURCE_TRUST = {
    "filing": 1.0, "results": 1.0, "transcript": 0.9, "macro": 0.9,
    "exchange": 0.9, "news": 0.6, "rss": 0.5, "social": 0.2,
}

@dataclass
class Doc:
    doc_id: str
    company: Optional[str]          # e.g. "A17"; None for market-wide
    kind: str                       # key of SOURCE_TRUST
    date: str                       # ISO date (already shifted by organisers)
    source: str                     # publisher / account
    text: str
    meta: dict = field(default_factory=dict)

    @property
    def trust(self) -> float:
        return SOURCE_TRUST.get(self.kind, 0.1)

@dataclass
class Claim:
    text: str
    doc_id: str
    quote: str                      # exact passage copied from the document
