"""
algorithm/async_dioe.py
------------------------
Async version of run_dioe.

DIOE is inherently sequential within one input — each round depends on
the previous round's elimination results. So this is NOT parallelised
internally. It is async only so it can be awaited by the async runner
while other inputs run concurrently in the same event loop.
"""

from __future__ import annotations
import math
from neurips.config import ACTION_SPACES, LABEL_ARMS, ESC_PREFIX, BUDGET_B, DELTA
from neurips.agents.async_caller import async_call_llm
from neurips.algorithm.dioe import (
    DIEOResult,
    _empirical_probs,
    _confidence_width,
    _empirical_gaps,
    _make_result,
)


async def async_run_dioe(
    node   : str,
    text   : str,
    budget : int   = BUDGET_B,
    delta  : float = DELTA,
) -> DIEOResult:
    """
    Async DIOE. Identical logic to run_dioe; uses async_call_llm instead
    of call_llm so the event loop can run other inputs while waiting for
    each API response.
    """
    arms       = ACTION_SPACES[node]
    K_s        = len(arms)

    pull_counts      = {a: 0 for a in arms}
    active_arms      = set(arms)
    total_pulls      = 0
    rounds           = 0
    history          = []
    last_delta_label = None
    last_delta_route = None

    while total_pulls < budget:

        n_active         = len(active_arms)
        budget_remaining = budget - total_pulls

        is_complete_round = (budget_remaining >= n_active)
        n_calls           = n_active if is_complete_round else budget_remaining

        for _ in range(n_calls):
            response = await async_call_llm(node, text)
            if response in pull_counts:
                pull_counts[response] += 1
            else:
                pull_counts["esc_human"] += 1
            total_pulls += 1

        if not is_complete_round:
            break

        rounds += 1

        p_hat = _empirical_probs(pull_counts, total_pulls)
        eps   = _confidence_width(K_s, delta, total_pulls)

        # Track gaps from this round (before elimination) for logging
        _al = [a for a in active_arms if a in LABEL_ARMS]
        _ae = [a for a in active_arms if a.startswith(ESC_PREFIX)]
        last_delta_label, last_delta_route = _empirical_gaps(p_hat, _al, _ae)

        ucb = {a: p_hat[a] + eps for a in active_arms}
        lcb = {a: p_hat[a] - eps for a in active_arms}

        best_arm = max(active_arms, key=lambda a: p_hat[a])

        to_eliminate = {
            a for a in active_arms
            if ucb[a] < lcb[best_arm] and a != best_arm
        }
        active_arms -= to_eliminate
        history.append(sorted(active_arms))

        if len(active_arms) == 1:
            action = next(iter(active_arms))
            return _make_result(
                action, node, total_pulls, rounds,
                "single_arm", pull_counts, p_hat,
                active_arms, history,
                delta_label=last_delta_label, delta_route=last_delta_route,
            )

        active_label = [a for a in active_arms if a in LABEL_ARMS]
        active_esc   = [a for a in active_arms if a.startswith(ESC_PREFIX)]

        route_gap_resolved = (len(active_esc) <= 1)

        if route_gap_resolved:
            best_label = max(active_label, key=lambda a: p_hat[a]) \
                         if active_label else None
            best_esc   = active_esc[0] if active_esc else None

            if best_label is not None and best_esc is not None:
                if lcb[best_label] > ucb[best_esc]:
                    return _make_result(
                        best_label, node, total_pulls, rounds,
                        "elimination", pull_counts, p_hat,
                        active_arms, history,
                        delta_label=last_delta_label, delta_route=last_delta_route,
                    )
                if lcb[best_esc] > ucb[best_label]:
                    return _make_result(
                        best_esc, node, total_pulls, rounds,
                        "elimination", pull_counts, p_hat,
                        active_arms, history,
                        delta_label=last_delta_label, delta_route=last_delta_route,
                    )

            elif best_label is not None and best_esc is None:
                if len(active_label) == 1:
                    return _make_result(
                        best_label, node, total_pulls, rounds,
                        "elimination", pull_counts, p_hat,
                        active_arms, history,
                        delta_label=last_delta_label, delta_route=last_delta_route,
                    )
                sorted_labels = sorted(active_label, key=lambda a: p_hat[a], reverse=True)
                if lcb[sorted_labels[0]] > ucb[sorted_labels[1]]:
                    return _make_result(
                        sorted_labels[0], node, total_pulls, rounds,
                        "elimination", pull_counts, p_hat,
                        active_arms, history,
                        delta_label=last_delta_label, delta_route=last_delta_route,
                    )

    p_hat = _empirical_probs(pull_counts, total_pulls)
    return _make_result(
        "esc_human", node, total_pulls, rounds,
        "budget_exhausted", pull_counts, p_hat,
        active_arms, history,
        delta_label=last_delta_label, delta_route=last_delta_route,
    )
