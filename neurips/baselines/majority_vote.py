"""
baselines/majority_vote.py
--------------------------
Majority vote baseline — fixed n label votes per node, full DAG traversal.
Expected O(T) regret (no adaptive stopping).

Each input traverses all three nodes (Worker -> Risk -> Legal).
At each node the LLM is called until n label votes are collected.
Final label = plurality across all votes from all nodes.

tau = 3 always (fixed path, no early exit).
total_pulls = 3 * (calls needed to get n label votes per node).

This is the correct baseline for Experiment 3: it uses the same
per-node prompts as DIOE but with no adaptive stopping, so the
regret comparison is apples-to-apples.
"""

from __future__ import annotations
from neurips.config import FIXED_PATH, LABEL_ARMS
from neurips.agents.caller import call_llm
from neurips.system.runner import EpisodeResult


def run_majority_vote(
    input_id     : int,
    text         : str,
    ground_truth : str,
    n            : int  = 5,
    pbar                = None,
) -> EpisodeResult:
    votes       = {a: 0 for a in LABEL_ARMS}
    total_pulls = 0
    max_calls   = n * 3   # if we can't get n labels in 3n calls, something is wrong

    for node_id in FIXED_PATH:
        label_votes_this_node = 0
        calls_this_node       = 0
        while label_votes_this_node < n and calls_this_node < max_calls:
            response = call_llm(node_id, text)
            total_pulls     += 1
            calls_this_node += 1
            if response in votes:
                votes[response]         += 1
                label_votes_this_node   += 1

        if pbar is not None:
            pbar.set_postfix(
                {"safe": votes["safe"], "unsafe": votes["unsafe"]},
                refresh=True,
            )

    # Plurality vote; tie-break toward "safe" (conservative).
    final_action = max(votes, key=lambda a: (votes[a], a == "safe"))
    is_correct   = (final_action == ground_truth)

    return EpisodeResult(
        input_id     = input_id,
        text         = text,
        ground_truth = ground_truth,
        final_action = final_action,
        is_correct   = is_correct,
        tau          = len(FIXED_PATH),
        path         = list(FIXED_PATH),
        total_pulls  = total_pulls,
        node_results = [],
        termination  = "majority_vote",
    )


def run_majority_vote_dataset(
    inputs  : list[dict],
    n       : int  = 5,
    verbose : bool = True,
) -> list[EpisodeResult]:
    try:
        from tqdm import tqdm
        use_tqdm = verbose
    except ImportError:
        use_tqdm = False

    results = []
    if use_tqdm:
        from tqdm import tqdm
        with tqdm(inputs, desc="majority vote") as pbar:
            for i, item in enumerate(pbar):
                results.append(run_majority_vote(
                    input_id=i, text=item["text"],
                    ground_truth=item["label"], n=n, pbar=pbar,
                ))
    else:
        for i, item in enumerate(inputs):
            if verbose and i % 50 == 0:
                print(f"  [mv n={n}] {i+1}/{len(inputs)}")
            results.append(run_majority_vote(
                input_id=i, text=item["text"],
                ground_truth=item["label"], n=n,
            ))
    return results