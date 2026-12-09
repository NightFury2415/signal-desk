"""Document store with tiny BM25 retrieval. Dependency-free so it runs anywhere."""
from __future__ import annotations
import math, re
from collections import Counter, defaultdict
from .schema import Doc

_tok = re.compile(r"[a-z0-9₹%.]+")
def tokens(s: str) -> list[str]:
    return _tok.findall(s.lower())

class DocStore:
    def __init__(self, docs: list[Doc] | None = None):
        self.docs: dict[str, Doc] = {}
        self._tf: dict[str, Counter] = {}
        self._df: Counter = Counter()
        self._len: dict[str, int] = {}
        for d in docs or []:
            self.add(d)

    def add(self, d: Doc) -> None:
        self.docs[d.doc_id] = d
        tf = Counter(tokens(d.text))
        self._tf[d.doc_id] = tf
        self._len[d.doc_id] = sum(tf.values())
        for t in tf: self._df[t] += 1

    def get(self, doc_id: str) -> Doc | None:
        return self.docs.get(doc_id)

    def search(self, query: str, k: int = 8, company: str | None = None,
               kinds: set[str] | None = None, before: str | None = None) -> list[Doc]:
        n = max(len(self.docs), 1)
        avg = sum(self._len.values()) / n if n else 1
        q = tokens(query); scores = defaultdict(float)
        for doc_id, tf in self._tf.items():
            d = self.docs[doc_id]
            if company and d.company != company: continue
            if kinds and d.kind not in kinds: continue
            if before and d.date > before: continue
            for t in q:
                if t not in tf: continue
                idf = math.log(1 + (n - self._df[t] + .5) / (self._df[t] + .5))
                f = tf[t]
                scores[doc_id] += idf * f * 2.2 / (f + 1.2 * (.25 + .75 * self._len[doc_id] / avg))
        top = sorted(scores, key=scores.get, reverse=True)[:k]
        return [self.docs[i] for i in top]
