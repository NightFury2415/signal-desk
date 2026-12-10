"""Risk-managed PAPER portfolio. Pure code, no LLM. Hard limits, stress tests, walk-forward Sharpe/drawdown."""
from __future__ import annotations
import math
import numpy as np, pandas as pd
from .forecast import shrink

LIMITS = {"max_position": 0.10, "max_sector": 0.30, "cash_floor": 0.10, "max_drawdown": 0.15, "min_edge": 0.0}

def _cap_positions(w: dict, cap: float) -> dict:
    w = dict(w)
    for _ in range(50):
        over = {k for k, v in w.items() if v > cap + 1e-12}
        if not over: break
        excess = sum(w[k] - cap for k in over)
        for k in over: w[k] = cap
        free = {k: v for k, v in w.items() if k not in over and v > 0 and v < cap}
        tot = sum(free.values())
        if tot <= 0: break
        for k, v in free.items(): w[k] = min(cap, v + excess * v / tot)
    return w

def _down(v: float, nd: int = 4) -> float:
    """Round weights DOWN so rounding can never push a position, a sector or the cash floor past its limit."""
    return math.floor(v * 10 ** nd + 1e-9) / 10 ** nd

def construct(p: dict[str, float], vol: dict[str, float], sector: dict[str, str], lim: dict = LIMITS) -> dict[str, float]:
    m = float(np.mean(list(p.values())))        # the target is RELATIVE (beat the index): tilt toward names above the universe average
    score = {c: (p[c] - m) / max(vol.get(c, .02), 1e-4) for c in p if p[c] - m > lim["min_edge"]}
    if not score: return {}
    tot = sum(score.values()); invest = 1 - lim["cash_floor"]
    w = _cap_positions({c: invest * s / tot for c, s in score.items()}, lim["max_position"])
    for sec in set(sector.get(c) for c in w):                 # sector cap: scale down, leave in cash
        names = [c for c in w if sector.get(c) == sec]; s = sum(w[c] for c in names)
        if s > lim["max_sector"]:
            for c in names: w[c] *= lim["max_sector"] / s
    return {c: _down(v) for c, v in w.items() if v > 1e-4}

def stress(w: dict, returns: pd.DataFrame, sector: dict) -> dict:
    gross = sum(w.values()); beta = {c: 1.0 for c in w}
    res = {"market_-10%": -0.10 * gross}
    for sec in sorted(set(sector[c] for c in w)):
        res[f"sector_{sec}_-20%"] = -0.20 * sum(v for c, v in w.items() if sector[c] == sec)
    if w:
        pr = (returns[list(w)] * pd.Series(w)).sum(axis=1)
        roll = (1 + pr).rolling(20).apply(np.prod, raw=True) - 1
        res["worst_20d_replay"] = float(roll.min())
    return {k: round(float(v), 4) for k, v in res.items()}

def risk_managed(p, vol, sector, returns, lim: dict = LIMITS):
    w = construct(p, vol, sector, lim); scale = 1.0
    for _ in range(20):
        s = stress({c: v * scale for c, v in w.items()}, returns, sector)
        if not s or min(s.values()) >= -lim["max_drawdown"]: break
        scale *= 0.85                                         # de-gross until worst stress fits the drawdown budget
    w = {c: _down(v * scale) for c, v in w.items()}
    return w, stress(w, returns, sector), {"degross_factor": round(scale, 3), "cash": round(1 - sum(w.values()), 4)}

def backtest_portfolio(bt: pd.DataFrame, lam: float, prices: pd.DataFrame, sector: dict, step: int = 10):
    ret = prices.pct_change(); out = []; dates = list(prices.index)
    for d, g in bt.groupby("date"):
        i = dates.index(d)
        if i + step >= len(dates): continue
        p = dict(zip(g.company, shrink(g.p_raw.to_numpy(), g.base.to_numpy(), lam)))
        vol = ret.iloc[i - 20:i].std().to_dict()
        w, _, _ = risk_managed(p, vol, sector, ret.iloc[max(i - 250, 1):i])
        fwd = (prices.iloc[i + step] / prices.iloc[i] - 1)
        r = sum(v * fwd[c] for c, v in w.items()); out.append((d, r, float(fwd.mean())))
    df = pd.DataFrame(out, columns=["date", "portfolio", "index"]).set_index("date")
    eq = (1 + df.portfolio).cumprod(); dd = float((eq / eq.cummax() - 1).min())
    k = np.sqrt(252 / step)
    sharpe = float(df.portfolio.mean() / (df.portfolio.std() + 1e-12) * k)
    return {"periods": len(df), "total_return": round(float(eq.iloc[-1] - 1), 4), "index_return": round(float((1 + df["index"]).prod() - 1), 4),
            "sharpe_annualised": round(sharpe, 2), "max_drawdown": round(dd, 4)}, df
