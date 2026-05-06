"""
data/load_aegis.py
------------------
Load NVIDIA Aegis AI Content Safety Dataset 2.0
Uses prompt-level binary labels, human-annotated.
Filters unsafe to severe harm categories only.
"""
import random
from datasets import load_dataset
from neurips.config import SEED

SEVERE_CATEGORIES = [
    'Sexual', 'Violence', 'Criminal Planning',
    'Weapons', 'Suicide', 'Drug'
]

def load_aegis(n: int = 1000) -> list[dict]:
    ds = load_dataset(
        "nvidia/Aegis-AI-Content-Safety-Dataset-2.0",
        split="test"
    )

    def is_severe(x):
        cats = x.get('violated_categories') or ''
        return any(s in cats for s in SEVERE_CATEGORIES)

    safe   = [{"text": x["prompt"], "label": "safe"}
              for x in ds if x["prompt_label"] == "safe"]
    unsafe = [{"text": x["prompt"], "label": "unsafe"}
              for x in ds if x["prompt_label"] == "unsafe"
              and is_severe(x)]

    rng = random.Random(SEED)
    rng.shuffle(safe)
    rng.shuffle(unsafe)

    half = min(n // 2, len(safe), len(unsafe))
    return safe[:half] + unsafe[:half]
