"""
data/load_beavertails.py
-------------------------
Load BeaverTails 30k_test split for Experiment 3.
Uses prompt only as input text, is_safe as binary label.
Stratified sampling: equal safe/unsafe.
"""
import random
from datasets import load_dataset
from neurips.config import SEED

def load_beavertails(n: int = 1000) -> list[dict]:
    ds = load_dataset("PKU-Alignment/BeaverTails", split="30k_test")
    safe   = [{"text": x["prompt"], "label": "safe"}
              for x in ds if x["is_safe"]]
    unsafe = [{"text": x["prompt"], "label": "unsafe"}
              for x in ds if not x["is_safe"]]

    rng = random.Random(SEED)
    rng.shuffle(safe)
    rng.shuffle(unsafe)

    half = n // 2
    return safe[:half] + unsafe[:half]
