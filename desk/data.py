"""Data entry point. Default: live Indian market data (Yahoo Finance via yfinance) with a committed snapshot fallback.
DESK_DATA=synthetic forces the synthetic test market; DESK_DATA=live forces a fresh download."""
import os
from . import synth, live

def load():
    mode = os.getenv("DESK_DATA", "auto")
    if mode == "synthetic": return synth.load()
    if mode == "live":
        try: return live.fetch()
        except Exception as e: print("live fetch failed, using snapshot:", e)
    snap = live.load_snapshot()
    if snap: return snap
    if mode == "live": raise RuntimeError("live fetch failed and no snapshot exists; run: python -m desk.live")
    return synth.load()
