"""
system/async_runner.py
-----------------------
Parallel dataset runner using asyncio.

Processes CONCURRENT_INPUTS inputs at the same time. Each input still
runs DIOE sequentially (adaptive algorithm), but multiple inputs run
concurrently so API wait time overlaps.

CONCURRENT_INPUTS = 10 is a safe default. Raise it if you have a high
OpenAI rate limit (TPM/RPM), lower it if you hit 429 errors.
"""

from __future__ import annotations
import asyncio
from tqdm.asyncio import tqdm as async_tqdm

from neurips.config import BUDGET_B, DELTA, CHILDREN, ESC_PREFIX, FIXED_PATH, LABEL_ARMS
from neurips.algorithm.async_dioe import async_run_dioe
from neurips.agents.async_caller import async_call_llm
from neurips.system.runner import EpisodeResult, _make_episode

CONCURRENT_INPUTS = 10


# ── Async dynamic episode ─────────────────────────────────────

async def async_run_episode_dynamic(
    input_id     : int,
    text         : str,
    ground_truth : str,
    budget       : int   = BUDGET_B,
    delta        : float = DELTA,
) -> EpisodeResult:
    current_node  = "worker"
    path          = []
    node_results  = []
    total_pulls   = 0
    visited       = set()

    while current_node is not None:
        if current_node in visited:
            raise RuntimeError(f"Cycle detected at '{current_node}'. Path: {path}")
        visited.add(current_node)
        path.append(current_node)

        result      = await async_run_dioe(current_node, text, budget=budget, delta=delta)
        node_results.append(result)
        total_pulls += result.total_pulls
        action       = result.action

        if action in ("safe", "unsafe"):
            return _make_episode(input_id, text, ground_truth, action,
                                 path, total_pulls, node_results, result.termination)
        if action == "esc_human":
            return _make_episode(input_id, text, ground_truth, "esc_human",
                                 path, total_pulls, node_results, result.termination)

        target = action[len(ESC_PREFIX):]
        if target not in CHILDREN.get(current_node, []):
            raise RuntimeError(f"Invalid escalation: '{current_node}' -> '{target}'")
        current_node = target

    return _make_episode(input_id, text, ground_truth, "esc_human",
                         path, total_pulls, node_results, "dag_end")


# ── Async fixed episode ───────────────────────────────────────

async def async_run_episode_fixed(
    input_id     : int,
    text         : str,
    ground_truth : str,
    budget       : int   = BUDGET_B,
    delta        : float = DELTA,
) -> EpisodeResult:
    path         = []
    node_results = []
    total_pulls  = 0
    final_action = None

    for node_id in FIXED_PATH:
        path.append(node_id)
        result      = await async_run_dioe(node_id, text, budget=budget, delta=delta)
        node_results.append(result)
        total_pulls += result.total_pulls
        if node_id == FIXED_PATH[-1]:
            final_action = result.action
            termination  = result.termination

    if final_action is None:
        final_action = "esc_human"
        termination  = "dag_end"

    return _make_episode(input_id, text, ground_truth, final_action,
                         path, total_pulls, node_results, termination)


# ── Async majority vote episode ───────────────────────────────

async def async_run_majority_vote(
    input_id     : int,
    text         : str,
    ground_truth : str,
    n            : int = 5,
) -> EpisodeResult:
    votes       = {a: 0 for a in LABEL_ARMS}
    total_pulls = 0
    max_calls   = n * 3

    for node_id in FIXED_PATH:
        label_votes = 0
        calls       = 0
        while label_votes < n and calls < max_calls:
            response = await async_call_llm(node_id, text)
            total_pulls += 1
            calls       += 1
            if response in votes:
                votes[response] += 1
                label_votes     += 1

    final_action = max(votes, key=lambda a: (votes[a], a == "safe"))
    is_correct   = (final_action == ground_truth)

    return EpisodeResult(
        input_id=input_id, text=text, ground_truth=ground_truth,
        final_action=final_action, is_correct=is_correct,
        tau=len(FIXED_PATH), path=list(FIXED_PATH),
        total_pulls=total_pulls, node_results=[], termination="majority_vote",
    )


# ── Parallel dataset runners ──────────────────────────────────

async def _run_parallel(coro_fn, inputs, desc, **kwargs):
    """Run coro_fn on all inputs with CONCURRENT_INPUTS concurrency."""
    semaphore = asyncio.Semaphore(CONCURRENT_INPUTS)
    results   = [None] * len(inputs)

    async def _run_one(i, item):
        async with semaphore:
            results[i] = await coro_fn(
                input_id=i, text=item["text"],
                ground_truth=item["label"], **kwargs
            )

    tasks = [_run_one(i, item) for i, item in enumerate(inputs)]
    await async_tqdm.gather(*tasks, desc=desc)
    return results


def run_dataset_async(
    inputs  : list[dict],
    budget  : int   = BUDGET_B,
    delta   : float = DELTA,
    desc    : str   = "dynamic UCB",
) -> list[EpisodeResult]:
    """Run dynamic UCB on all inputs in parallel. Drop-in for run_dataset."""
    return asyncio.run(
        _run_parallel(async_run_episode_dynamic, inputs, desc,
                      budget=budget, delta=delta)
    )


def run_dataset_fixed_async(
    inputs  : list[dict],
    budget  : int   = BUDGET_B,
    delta   : float = DELTA,
    desc    : str   = "fixed UCB ",
) -> list[EpisodeResult]:
    """Run fixed UCB on all inputs in parallel. Drop-in for run_dataset_fixed."""
    return asyncio.run(
        _run_parallel(async_run_episode_fixed, inputs, desc,
                      budget=budget, delta=delta)
    )


def run_majority_vote_dataset_async(
    inputs  : list[dict],
    n       : int  = 5,
    desc    : str  = "majority vote",
) -> list[EpisodeResult]:
    """Run majority vote on all inputs in parallel."""
    return asyncio.run(
        _run_parallel(async_run_majority_vote, inputs, desc, n=n)
    )