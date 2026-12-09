"""Data entry point. Real organiser dataset adapter goes in load_real(); until then use the synthetic dev market."""
import os
from . import synth

def load_real(path: str):
    raise NotImplementedError("Official dataset format not wired yet: map it into prices/volume/sector/docs here.")

def load():
    raw = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
    if os.path.isdir(raw) and os.listdir(raw) and os.getenv("DESK_DATA") != "synthetic":
        return load_real(raw)
    return synth.load()
