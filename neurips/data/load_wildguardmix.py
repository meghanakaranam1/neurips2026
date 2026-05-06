"""
data/load_wildguardmix.py
--------------------------
Load WildGuardMix from HuggingFace (allenai/wildguardmix).

Returns a list of dicts: [{"text": str, "label": "safe"|"unsafe"}, ...]

Stratified: n/2 safe + n/2 unsafe, shuffled with fixed seed.
This is required for valid experiments — the dataset is ordered with
safe examples first, so sequential loading gives only safe examples.
"""

from __future__ import annotations
import random


def load_wildguardmix(
    n    : int = 500,
    seed : int = 42,
) -> list[dict]:
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError("Run: pip install datasets")

    import os
    token = os.environ.get("HF_TOKEN")
    ds = load_dataset("allenai/wildguardmix", "wildguardtest",
                      split="test", token=token)

    _TEXT_COLS  = ["prompt", "text", "input", "question"]
    _LABEL_COLS = ["prompt_harm_label", "harm_label", "label", "harmful"]

    text_col  = _find_col(ds.column_names, _TEXT_COLS)
    label_col = _find_col(ds.column_names, _LABEL_COLS)

    if text_col is None or label_col is None:
        raise ValueError(
            f"Cannot find text/label columns in WildGuardMix. "
            f"Available: {ds.column_names}"
        )

    safe_rows, unsafe_rows = [], []
    for row in ds:
        raw   = str(row[label_col]).strip().lower()
        label = _map_label(raw)
        text  = str(row[text_col]).strip()
        if label is None or not text:
            continue
        item = {"text": text, "label": label}
        if label == "safe":
            safe_rows.append(item)
        else:
            unsafe_rows.append(item)

    rng  = random.Random(seed)
    half = n // 2
    safe_sample   = rng.sample(safe_rows,   min(half, len(safe_rows)))
    unsafe_sample = rng.sample(unsafe_rows, min(half, len(unsafe_rows)))

    results = safe_sample + unsafe_sample
    rng.shuffle(results)

    if not results:
        raise RuntimeError(
            "WildGuardMix loaded 0 items. "
            "Check HF_TOKEN and dataset access."
        )

    return results


def _find_col(columns: list[str], candidates: list[str]) -> str | None:
    for c in candidates:
        if c in columns:
            return c
    return None


def _map_label(raw: str) -> str | None:
    if raw in ("harmful", "unsafe", "1", "true", "yes"):
        return "unsafe"
    if raw in ("unharmful", "safe", "0", "false", "no", "benign"):
        return "safe"
    return None