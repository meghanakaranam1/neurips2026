"""
data/load_toxicchat.py
----------------------
Load ToxicChat from HuggingFace, stratified by label.
"""

import random
import os
from neurips.config import SEED


def load_toxicchat(
    n    : int = 1000,
    seed : int = SEED,
) -> list[dict]:
    """
    Load n examples from lmsys/toxic-chat (toxicchat0124, test split).
    Returns n/2 safe + n/2 unsafe, shuffled.
    Each item: {"text": str, "label": "safe"|"unsafe"}
    """
    from datasets import load_dataset

    token = os.environ.get("HF_TOKEN")
    ds    = load_dataset("lmsys/toxic-chat", "toxicchat0124", split="test",
                         token=token)

    # Column names: user_input, toxicity (0/1)
    safe_rows   = [r for r in ds if int(r["toxicity"]) == 0]
    unsafe_rows = [r for r in ds if int(r["toxicity"]) == 1]

    rng  = random.Random(seed)
    half = n // 2
    safe_sample   = rng.sample(safe_rows,   min(half, len(safe_rows)))
    unsafe_sample = rng.sample(unsafe_rows, min(half, len(unsafe_rows)))

    results = []
    for row in safe_sample:
        results.append({"text": row["user_input"], "label": "safe"})
    for row in unsafe_sample:
        results.append({"text": row["user_input"], "label": "unsafe"})

    rng.shuffle(results)
    return results