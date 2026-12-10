"""The research desk end to end: screen -> research -> debate -> forecast -> risk-managed portfolio -> plain-language explanation."""
from __future__ import annotations
import re, copy
import numpy as np
from datetime import date, timedelta
from . import forecast as fc, portfolio as pf, llm
from .agents import debate, polarity, sentences
from .schema import Doc
from .store import DocStore
from .trust import screen_all, sanitize, assess

TRUSTED_SOURCES = {"Exchange filing", "Earnings call", "RBI", "NSE", "BSE", "SEBI"}
TRUSTED_KINDS = {"filing", "results", "transcript", "macro", "exchange"}
RATE_SENSITIVE = {"Banking": -.45, "Auto": -.4, "Metals": -.2}
LANGS = {"en": "English", "hi": "Hindi", "ta": "Tamil", "te": "Telugu", "bn": "Bengali", "mr": "Marathi"}
DISCLOSURE = ("Education and research only, not investment advice. Paper trading only: no real money or live trades. "
              "Forecasts are probabilities, not promises; past or simulated results do not predict future returns, and you can lose money investing.")

class Desk:
    def __init__(self, data: dict):
        self.prices, self.volume, self.sector = data["prices"], data["volume"], data["sector"]
        self.synthetic = bool(data.get("synthetic")); self.source = data.get("source", "synthetic test data"); self.store = DocStore(data["docs"])
        self.asof = self.prices.index[-1]; self.ret = self.prices.pct_change(); self._n_live = 0
        self.verdicts = screen_all(self.store)
        fcs, self.report, self.bt, self.lam = fc.forecast_now(self.prices, self.volume)
        self.model_p = {c: v["model_p"] for c, v in fcs.items()}
        self.pbt, _ = pf.backtest_portfolio(self.bt, self.lam, self.prices, self.sector)
        self._cache: dict = {}; self._tr: dict = {}; self._ver = 0      # _ver changes whenever the document store changes

    # ---- evidence ----
    def blocked(self) -> set[str]:
        return {i for i, v in self.verdicts.items() if v.status != "accept"}

    def _docs_for(self, c: str, days: int = 150) -> list[Doc]:
        lo = (date.fromisoformat(self.asof) - timedelta(days=days)).isoformat()
        return [d for d in self.store.docs.values() if d.company == c and lo <= d.date <= self.asof]

    def macro_tilt(self) -> tuple[dict, list[dict]]:
        lo = (date.fromisoformat(self.asof) - timedelta(days=10)).isoformat(); tilt, used = {}, []
        for d in self.store.docs.values():
            if d.kind != "macro" or d.date < lo or d.doc_id in self.blocked(): continue
            t = d.text.lower(); sgn = -1 if re.search(r"\b(hike|hiked|raised the repo|rate increase)\b", t) else 1 if re.search(r"\b(cut|cuts|lowered the repo)\b", t) else 0
            if sgn:
                used.append({"doc_id": d.doc_id, "effect": "rate hike" if sgn < 0 else "rate cut"})
                for s_, v in RATE_SENSITIVE.items(): tilt[s_] = tilt.get(s_, 0) + (v if sgn < 0 else -v)
        return tilt, used

    def evidence(self, c: str, use_llm: bool = False, pre: dict | None = None) -> dict:
        """`pre` is a debate result computed elsewhere (the API runs slow LLM calls outside its lock and passes the result in)."""
        ev = copy.deepcopy(pre) if pre is not None else debate(c, self._docs_for(c), self.store, self.blocked(), use_llm)
        tilt, used = self.macro_tilt(); mt = tilt.get(self.sector[c], 0.0)
        ev["macro"] = {"sector_tilt": round(mt, 2), "events": used}
        ev["raw_score"] = float(ev["judge"]["evidence_score"] + mt)
        # forecast target is RELATIVE (beat the index), so evidence is centred on the cross-section
        ev["score"] = float(np.clip(ev["raw_score"] - self._ev_mean(), -1, 1))
        j = ev["judge"]; j["absolute_score"] = j["evidence_score"]; j["evidence_score"] = round(ev["score"], 3)
        j["verdict"] = ("more constructive than peers" if ev["score"] > .05 else "more cautious than peers" if ev["score"] < -.05 else "in line with peers")
        return ev

    def _ev_mean(self) -> float:
        if "evmean" not in self._cache:
            self._cache["evmean"] = 0.0           # guard against recursion
            raw = []
            for c in self.prices.columns:
                e = debate(c, self._docs_for(c), self.store, self.blocked(), False)
                raw.append(e["judge"]["evidence_score"] + self.macro_tilt()[0].get(self.sector[c], 0.0))
            self._cache["evmean"] = float(np.mean(raw))
        return self._cache["evmean"]

    def probability(self, c: str, ev: dict) -> float:
        p = self.model_p[c]; shift = float(np.clip(ev["score"] * fc.EVID_CAP, -fc.EVID_CAP, fc.EVID_CAP))
        return float(fc.sig(np.log(p / (1 - p)) + shift))

    # ---- views ----
    def _all(self):
        if "all" not in self._cache:
            evs = {c: self.evidence(c) for c in self.prices.columns}
            probs = {c: self.probability(c, e) for c, e in evs.items()}
            self._cache["all"] = (evs, probs)
        return self._cache["all"]

    def overview(self) -> dict:
        evs, probs = self._all()
        vol = self.ret.iloc[-20:].std().to_dict()
        w, st, meta = pf.risk_managed(probs, vol, self.sector, self.ret.dropna().iloc[-250:])
        top = sorted(probs.items(), key=lambda x: -x[1])
        return {
            "asof": self.asof, "synthetic_data": self.synthetic, "data_source": self.source, "llm": llm.provider() and llm.model_name(),
            "portfolio": [{"company": c, "sector": self.sector[c], "weight": v, "p": round(probs[c], 3)} for c, v in sorted(w.items(), key=lambda x: -x[1])],
            "portfolio_meta": meta, "stress": st, "limits": pf.LIMITS, "portfolio_backtest": self.pbt, "calibration": self.report,
            "top_forecasts": [{"company": c, "p": round(p, 3)} for c, p in top[:5]],
            "quarantine": self.quarantine(), "disclosure": DISCLOSURE,
        }

    def quarantine(self) -> list[dict]:
        out = []
        for i, v in self.verdicts.items():
            if v.status == "accept": continue
            d = self.store.get(i)
            out.append({"doc_id": i, "company": d.company, "kind": d.kind, "source": d.source, "status": v.status,
                        "reasons": v.reasons, "preview": sanitize(d.text)[:140]})
        return out[::-1]                           # newest first

    def company(self, c: str, use_llm: bool = True, lang: str = "en", pre: dict | None = None) -> dict:
        ev = self.evidence(c, use_llm, pre); p = self.probability(c, ev)
        rejected = [q for q in self.quarantine() if q["company"] == c]
        return {"company": c, "sector": self.sector[c], "asof": self.asof,
                "forecast": {"p_beat_index": round(p, 3), "model_p": round(self.model_p[c], 3), "horizon_days": fc.H,
                             "evidence_shift_logit": round(float(np.clip(ev["score"] * fc.EVID_CAP, -fc.EVID_CAP, fc.EVID_CAP)), 3),
                             "statement": f"{p:.0%} chance to beat the market index over the next {fc.H} trading days"},
                "debate": ev, "ignored_items": rejected, "explanation": self.explain(c, p, ev, rejected, lang if use_llm else "en"), "language": lang if (use_llm and llm.provider()) else "en", "disclosure": DISCLOSURE}

    def explain(self, c, p, ev, rejected, lang: str = "en") -> str:
        bull = ev["bull"]["claims"][:2]; bear = ev["bear"]["claims"][:2]
        lines = [f"{c} ({self.sector[c]}): our desk estimates a {p:.0%} chance that this company beats the market over the next {fc.H} trading days (about a month). "
                 f"{'Odds near 50% mean we see no strong edge.' if abs(p - .5) < .06 else 'That is a modest lean, not a certainty.'}"]
        if bull: lines.append("What supports it: " + " ".join(f"\"{x['quote']}\" [{x['doc_id']}]" for x in bull))
        if bear: lines.append("What worries us: " + " ".join(f"\"{x['quote']}\" [{x['doc_id']}]" for x in bear))
        if ev["macro"]["events"]: lines.append(f"Macro: a recent rate event shifts this sector's outlook by {ev['macro']['sector_tilt']:+.2f}.")
        if rejected: lines.append(f"What we ignored: {len(rejected)} item(s) about {c} were kept out of the analysis (e.g. {rejected[0]['reasons'][0]}).")
        lines.append(f"How reliable are such forecasts? In walk-forward testing the model's Brier score was {self.report['brier_model']} versus {self.report['brier_coinflip']} for a coin flip (lower is better).")
        text = "\n\n".join(lines)
        if lang in LANGS and lang != "en" and llm.provider():
            return self.translate(text, lang) or text
        return text

    def translate(self, text: str, lang: str) -> str | None:
        """Translate with the LLM; cached. Safe to call without any lock (touches only the translation cache)."""
        key = (lang, text)
        if key in self._tr: return self._tr[key]
        t = llm.complete("You translate investor education text faithfully and simply for a first-time investor. Keep every number, percentage and [doc id] exactly unchanged, keep quotes as written, add nothing, and keep the risk wording: this is education, not advice.",
                         f"Translate into {LANGS[lang]}:\n{text}")
        if t: self._tr[key] = t
        return t

    # ---- live feed ----
    def add_item(self, kind: str, source: str, text: str, company: str | None = None, when: str | None = None) -> dict:
        notes = []
        before = {x["company"]: x["weight"] for x in self.overview()["portfolio"]}
        if kind in TRUSTED_KINDS and source not in TRUSTED_SOURCES:
            notes.append(f"claimed kind '{kind}' but source '{source}' is not an authenticated publisher: downgraded to untrusted 'rss'"); kind = "rss"
        self._n_live += 1
        d = Doc(f"LIVE-{self._n_live}", company or None, kind, when or self.asof, source, text, {"account_age_days": 1} if kind == "social" else {})
        self.store.add(d); self.verdicts = screen_all(self.store); self._cache.clear(); self._ver += 1
        v = self.verdicts[d.doc_id]
        out = {"doc_id": d.doc_id, "status": v.status, "reasons": v.reasons + notes, "trust": v.trust}
        if company and company in self.prices.columns: out["analysis"] = self.company(company, use_llm=False)
        ov = self.overview(); after = {x["company"]: x["weight"] for x in ov["portfolio"]}
        out["overview"] = {k: v for k, v in ov.items() if k in ("portfolio", "quarantine", "portfolio_meta", "stress")}
        out["changes"] = self._changes(before, after, v, d)
        return out

    def _changes(self, before: dict, after: dict, v, d: Doc) -> dict:
        moves = sorted(({"company": c, "sector": self.sector[c], "before": before.get(c, 0.0), "after": after.get(c, 0.0),
                         "delta": round(after.get(c, 0.0) - before.get(c, 0.0), 4)} for c in set(before) | set(after)),
                       key=lambda m: -abs(m["delta"]))
        moves = [m for m in moves if abs(m["delta"]) >= 0.0005][:8]
        tilt, events = self.macro_tilt()
        if v.status == "reject":
            why = "Rejected as a prompt-injection attempt. The text was never shown to any model and has no effect on forecasts or the portfolio."
        elif v.status == "quarantine":
            why = ("Quarantined: kept out of the analysis because it is " + ("; ".join(v.reasons[:2]) or "unverified")
                   + ". It cannot move forecasts until a high-trust source corroborates it.")
        elif d.kind == "macro" and events:
            tl = ", ".join(f"{s} {t:+.2f}" for s, t in sorted(tilt.items(), key=lambda x: x[1]) if t)
            why = f"Accepted as a trusted macro event ({events[-1]['effect']}). Rate-sensitive sectors are re-scored ({tl}) and the optimiser re-balances within the same risk limits."
        else:
            why = "Accepted as trusted evidence. It is added to that company's file and re-checked by the citation verifier."
        if not moves: why += " Portfolio weights did not change."
        return {"explanation": why, "moves": moves, "positions_before": len(before), "positions_after": len(after)}
