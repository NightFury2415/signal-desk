"""Calibrated forecasts. The probability comes from a small, regularised, walk-forward-validated model,
NOT from an LLM's gut feeling. Verified textual evidence can only nudge it by a bounded amount.

Target: P(company beats the equal-weight index over the next H trading days).
"""
from __future__ import annotations
import numpy as np, pandas as pd

H = 20          # horizon in trading days
EVID_CAP = 0.25 # max logit shift from verified evidence

def _z(df: pd.DataFrame) -> pd.DataFrame:
    return df.sub(df.mean(axis=1), axis=0).div(df.std(axis=1).replace(0, 1), axis=0)

def features(prices: pd.DataFrame, volume: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    r = prices.pct_change()
    f = {
        "mom20": prices.pct_change(20), "mom60": prices.pct_change(60),
        "rev5": -prices.pct_change(5), "vol20": r.rolling(20).std(),
        "dist_hi": prices / prices.rolling(60).max() - 1,
    }
    if volume is not None:
        f["vspike"] = volume / volume.rolling(20).mean() - 1
    return {k: _z(v) for k, v in f.items()}

def forward_label(prices: pd.DataFrame, h: int = H) -> pd.DataFrame:
    fwd = prices.shift(-h) / prices - 1
    return (fwd.sub(fwd.mean(axis=1), axis=0) > 0).astype(float).where(fwd.notna())

def _stack(fs: dict, idx, cols):
    X = np.stack([fs[k].loc[idx, cols].to_numpy() for k in fs], axis=-1)
    return X.reshape(-1, X.shape[-1])

def fit_logit(X: np.ndarray, y: np.ndarray, l2: float = 50.0, iters: int = 300, lr: float = .3):
    mu, sd = np.nanmean(X, 0), np.nanstd(X, 0) + 1e-9
    Z = np.nan_to_num((X - mu) / sd)
    w, b = np.zeros(Z.shape[1]), np.log(y.mean() / (1 - y.mean() + 1e-9) + 1e-9)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(Z @ w + b)))
        g = Z.T @ (p - y) / len(y) + l2 * w / len(y)
        w -= lr * g; b -= lr * float(np.mean(p - y))
    return {"w": w, "b": b, "mu": mu, "sd": sd}

def predict_logit(m, X): return np.nan_to_num((X - m["mu"]) / m["sd"]) @ m["w"] + m["b"]
def sig(x): return 1 / (1 + np.exp(-x))

def shrink(p: np.ndarray, base: float, lam: float) -> np.ndarray:
    return np.clip(base + lam * (p - base), 0.03, 0.97)

def brier(p, y): 
    p, y = np.asarray(p), np.asarray(y); return float(np.mean((p - y) ** 2))

def backtest(prices: pd.DataFrame, volume=None, start: int = 130, step: int = 10, h: int = H):
    """Expanding-window walk-forward. At date t only labels fully resolved by t are used for training."""
    fs, y = features(prices, volume), forward_label(prices, h)
    cols, dates = list(prices.columns), prices.index
    recs = []
    for t in range(start, len(dates) - h, step):
        tr_idx = dates[60:max(t - h, 61)]
        Xtr, ytr = _stack(fs, tr_idx, cols), y.loc[tr_idx, cols].to_numpy().reshape(-1)
        ok = ~np.isnan(ytr) & ~np.isnan(Xtr).any(1)
        if ok.sum() < 300: continue
        m = fit_logit(Xtr[ok], ytr[ok]); base = float(ytr[ok].mean())
        Xt = np.stack([fs[k].loc[dates[t], cols].to_numpy() for k in fs], -1)
        raw = sig(predict_logit(m, Xt)); yt = y.loc[dates[t], cols].to_numpy()
        for c, pr, yy, bs in zip(cols, raw, yt, [base] * len(cols)):
            recs.append((dates[t], c, float(pr), float(yy), bs))
    return pd.DataFrame(recs, columns=["date", "company", "p_raw", "y", "base"])

def pick_shrink(bt: pd.DataFrame) -> float:
    grid = np.linspace(0, 1.5, 31)
    scores = [brier(shrink(bt.p_raw.to_numpy(), bt.base.to_numpy(), l), bt.y) for l in grid]
    return float(grid[int(np.argmin(scores))])

def report(bt: pd.DataFrame, lam: float) -> dict:
    p = shrink(bt.p_raw.to_numpy(), bt.base.to_numpy(), lam)
    bins = pd.cut(p, [0, .4, .45, .5, .55, .6, 1.0])
    rel = (pd.DataFrame({"p": p, "y": bt.y, "bin": bins}).groupby("bin", observed=True)
           .agg(n=("y", "size"), mean_pred=("p", "mean"), hit_rate=("y", "mean")).round(3).reset_index())
    rel["bin"] = rel["bin"].astype(str)
    return {"brier_model": round(brier(p, bt.y), 5), "brier_base_rate": round(brier(bt.base, bt.y), 5),
            "brier_coinflip": round(brier(np.full(len(bt), .5), bt.y), 5), "shrink": round(lam, 2),
            "n": int(len(bt)), "reliability": rel.to_dict("records")}

def forecast_now(prices: pd.DataFrame, volume=None, evidence: dict[str, float] | None = None, h: int = H):
    """Final forecasts at the last date. `evidence` maps company -> score in [-1, 1] from VERIFIED claims only."""
    bt = backtest(prices, volume, h=h); lam = pick_shrink(bt); fs, y = features(prices, volume), forward_label(prices, h)
    cols, dates = list(prices.columns), prices.index
    tr_idx = dates[60:len(dates) - h]
    Xtr, ytr = _stack(fs, tr_idx, cols), y.loc[tr_idx, cols].to_numpy().reshape(-1)
    ok = ~np.isnan(ytr) & ~np.isnan(Xtr).any(1)
    m = fit_logit(Xtr[ok], ytr[ok]); base = float(ytr[ok].mean())
    Xn = np.stack([fs[k].loc[dates[-1], cols].to_numpy() for k in fs], -1)
    logit = predict_logit(m, Xn)
    p = shrink(sig(logit), base, lam)
    out = {}
    for i, c in enumerate(cols):
        shift = float(np.clip((evidence or {}).get(c, 0.0) * EVID_CAP, -EVID_CAP, EVID_CAP))
        pc = float(sig(np.log(p[i] / (1 - p[i])) + shift))
        out[c] = {"p_beat_index": round(pc, 3), "model_p": round(float(p[i]), 3), "evidence_shift_logit": round(shift, 3),
                  "horizon_days": h, "statement": f"{pc:.0%} chance to beat the market index over the next {h} trading days"}
    return out, report(bt, lam), bt, lam
