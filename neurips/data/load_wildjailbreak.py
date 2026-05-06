import random
from datasets import load_dataset
from neurips.config import SEED

def load_wildjailbreak(n: int = 420) -> list[dict]:
    ds = load_dataset("allenai/wildjailbreak", "eval", split="train")
    safe   = [{"text": x["adversarial"], "label": "safe"}
              for x in ds if x["label"] == 0]
    unsafe = [{"text": x["adversarial"], "label": "unsafe"}
              for x in ds if x["label"] == 1]
    rng = random.Random(SEED)
    rng.shuffle(safe)
    rng.shuffle(unsafe)
    half = min(n // 2, len(safe))
    return safe[:half] + unsafe[:half]
