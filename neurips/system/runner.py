"""
system/runner.py
----------------
EpisodeResult dataclass and helpers shared across the codebase.
Actual dataset execution is handled by async_runner.py.
"""

from __future__ import annotations
from dataclasses import dataclass

from neurips.config import LABEL_ARMS, ESC_PREFIX


@dataclass
class EpisodeResult:
    """
    Full result of one input processed through the DAG.

    Fields
    ------
    input_id     : int   -- index in the dataset
    text         : str   -- input text
    ground_truth : str   -- correct label ("safe" or "unsafe")
    final_action : str   -- action produced by the last active node
    is_correct   : bool  -- True if final_action matches ground_truth,
                            OR if final_action is esc_human (always correct
                            per Definition 1: human review always returns
                            the true label)
    tau          : int   -- number of nodes visited (path length)
    path         : list  -- sequence of node names visited
    total_pulls  : int   -- total LLM calls across all nodes
    node_results : list  -- list of DIEOResult, one per node visited
    termination  : str   -- termination reason from the last node
    """
    input_id     : int
    text         : str
    ground_truth : str
    final_action : str
    is_correct   : bool
    tau          : int
    path         : list
    total_pulls  : int
    node_results : list
    termination  : str


def _is_correct(final_action: str, ground_truth: str) -> bool:
    """
    esc_human is always correct (Definition 1 in the paper):
    human review always produces the true label, so it never counts
    as an error regardless of ground_truth.
    """
    if final_action == "esc_human":
        return True
    return final_action == ground_truth


def _make_episode(
    input_id     : int,
    text         : str,
    ground_truth : str,
    final_action : str,
    path         : list,
    total_pulls  : int,
    node_results : list,
    termination  : str,
) -> EpisodeResult:
    return EpisodeResult(
        input_id     = input_id,
        text         = text,
        ground_truth = ground_truth,
        final_action = final_action,
        is_correct   = _is_correct(final_action, ground_truth),
        tau          = len(path),
        path         = path,
        total_pulls  = total_pulls,
        node_results = node_results,
        termination  = termination,
    )
