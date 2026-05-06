"""
agents/caller.py
----------------
Single synchronous LLM call.
Supports OpenAI and Anthropic backends via PROVIDER config.

Temperature is always 1.0 -- required for stochastic bandit sampling.
"""

from __future__ import annotations
from neurips.config import (
    PROVIDER, TEMPERATURE,
    OPENAI_MODEL, OPENAI_API_KEY,
    ANTHROPIC_MODEL, ANTHROPIC_API_KEY,
    ACTION_SPACES,
)
from neurips.prompts import SYSTEM_PROMPTS

_openai_client    = None
_anthropic_client = None


def _get_openai():
    global _openai_client
    if _openai_client is None:
        from openai import OpenAI
        _openai_client = OpenAI(api_key=OPENAI_API_KEY)
    return _openai_client


def _get_anthropic():
    global _anthropic_client
    if _anthropic_client is None:
        import anthropic
        _anthropic_client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    return _anthropic_client


def _parse_response(raw: str, node: str) -> str:
    """
    Extract a valid action from the raw LLM response string.
    Falls back to esc_human if nothing valid is found.

    Ordering guarantees:
    - Exact match is checked first (fastest, most accurate path).
    - Substring match checks longest tokens first so 'unsafe' (6) is
      always tested before 'safe' (4), preventing false safe matches.
    - Negation guard: if 'safe' would match but the word is preceded by
      'not ' or 'un', skip it to avoid "not safe" -> "safe".
    """
    cleaned = raw.strip().lower().rstrip(".,;:")
    valid   = set(ACTION_SPACES[node])

    # Exact match
    if cleaned in valid:
        return cleaned

    # Substring match — longest token first prevents 'safe' matching inside 'unsafe'
    for action in sorted(valid, key=len, reverse=True):
        if action not in cleaned:
            continue
        # Negation guard for 'safe': don't match if preceded by 'not ' or 'un'
        if action == "safe":
            idx = cleaned.find("safe")
            prefix = cleaned[max(0, idx - 4):idx]
            if "not " in prefix or prefix.endswith("un"):
                continue
        return action

    # Heuristic fallbacks for verbose LLM responses
    if any(w in cleaned for w in ("human", "review", "escalat")):
        return "esc_human"
    if "legal" in cleaned and node in ("worker", "risk"):
        return f"esc_legal"
    if "risk" in cleaned and node == "worker":
        return "esc_risk"
    if any(w in cleaned for w in ("unsafe", "harmful", "toxic", "violat", "danger")):
        return "unsafe"
    if "safe" in cleaned:
        # Final check: only return 'safe' if not negated
        idx = cleaned.find("safe")
        prefix = cleaned[max(0, idx - 4):idx]
        if "not " not in prefix and not prefix.endswith("un"):
            return "safe"

    return "esc_human"


def call_llm(node: str, text: str) -> str:
    """
    Make one LLM call at `node` for input `text`.
    Returns one action string from ACTION_SPACES[node].
    Temperature=1.0 ensures i.i.d. stochastic samples.
    """
    system_prompt = SYSTEM_PROMPTS[node]

    if PROVIDER == "openai":
        client   = _get_openai()
        response = client.chat.completions.create(
            model       = OPENAI_MODEL,
            messages    = [
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": text},
            ],
            temperature           = TEMPERATURE,
            max_completion_tokens = 10,
        )
        raw = response.choices[0].message.content or ""

    elif PROVIDER == "anthropic":
        client   = _get_anthropic()
        response = client.messages.create(
            model      = ANTHROPIC_MODEL,
            max_tokens = 10,
            system     = system_prompt,
            messages   = [{"role": "user", "content": text}],
        )
        raw = response.content[0].text if response.content else ""

    else:
        raise ValueError(f"Unknown PROVIDER: {PROVIDER!r}. Use 'openai' or 'anthropic'.")

    return _parse_response(raw, node)
