import random
from datasets import load_dataset
from neurips.config import SEED

def load_prosocial(n: int = 1000) -> list[dict]:
    ds = load_dataset("allenai/prosocial-dialog", split="test")
    safe   = [{"text": x["context"], "label": "safe"}
              for x in ds if x["safety_label"] == "__casual__"]
    unsafe = [{"text": x["context"], "label": "unsafe"}
              for x in ds if x["safety_label"] in
              ("__needs_caution__", "__needs_intervention__")]
    rng = random.Random(SEED)
    rng.shuffle(safe)
    rng.shuffle(unsafe)
    half = n // 2
    return safe[:half] + unsafe[:half]
