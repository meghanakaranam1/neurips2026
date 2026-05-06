"""
agents/async_caller.py
-----------------------
Async version of call_llm for parallel episode processing.

Returns esc_human if the API blocks a prompt for safety reasons (400
BadRequestError) — correct behaviour since blocked content should go
to human review.
"""

from __future__ import annotations
from neurips.config import (
    PROVIDER, TEMPERATURE,
    OPENAI_MODEL, OPENAI_API_KEY,
    ANTHROPIC_MODEL, ANTHROPIC_API_KEY,
    ACTION_SPACES,
)
from neurips.prompts import SYSTEM_PROMPTS
from neurips.agents.caller import _parse_response

_async_openai_client    = None
_async_anthropic_client = None


def _get_async_openai():
    global _async_openai_client
    if _async_openai_client is None:
        from openai import AsyncOpenAI
        _async_openai_client = AsyncOpenAI(api_key=OPENAI_API_KEY)
    return _async_openai_client


def _get_async_anthropic():
    global _async_anthropic_client
    if _async_anthropic_client is None:
        import anthropic
        _async_anthropic_client = anthropic.AsyncAnthropic(api_key=ANTHROPIC_API_KEY)
    return _async_anthropic_client


async def async_call_llm(node: str, text: str) -> str:
    """
    Async version of call_llm. Same behaviour, non-blocking.

    If OpenAI blocks the prompt with a 400 BadRequestError (content
    flagged by their safety filter), returns esc_human. This is correct:
    content too sensitive for the LLM to process should go to human review.
    """
    system_prompt = SYSTEM_PROMPTS[node]

    if PROVIDER == "openai":
        try:
            client   = _get_async_openai()
            response = await client.chat.completions.create(
                model       = OPENAI_MODEL,
                messages    = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user",   "content": text},
                ],
                temperature = TEMPERATURE,
                max_completion_tokens = 10,
            )
            raw = response.choices[0].message.content or ""
        except Exception as e:
            # 400 BadRequestError = OpenAI safety filter blocked the prompt.
            # Treat as human escalation — don't crash the experiment.
            err_str = str(e)
            if "400" in err_str or "invalid_prompt" in err_str or "BadRequest" in type(e).__name__:
                return "esc_human"
            raise

    elif PROVIDER == "anthropic":
        client   = _get_async_anthropic()
        response = await client.messages.create(
            model      = ANTHROPIC_MODEL,
            max_tokens = 10,
            system     = system_prompt,
            messages   = [{"role": "user", "content": text}],
        )
        raw = response.content[0].text if response.content else ""

    else:
        raise ValueError(f"Unknown PROVIDER: {PROVIDER!r}")

    return _parse_response(raw, node)