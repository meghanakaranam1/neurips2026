"""
algorithm/dioe.py
-----------------
Dynamic Identify-or-Escalate (DIOE) — Algorithm 1 from the paper.

Runs at a single node s on a single input x.
Returns one action from A_s with full bandit statistics logged.

Correctness notes:
  1. pull_counts tracks the RETURNED action, never the "intended" arm.
     The LLM is asked the same question each time; we record what it says.
  2. Confidence width uses total_pulls (n), not rounds (m).
     Paper: eps_n = sqrt(ln(2K/delta) / 2n).
  3. Empirical gaps delta_label and delta_route are computed over ACTIVE arms
     only (arms that survived elimination), not all arms. Using eliminated
     arms distorts the gap values logged and used in Experiment 2.
  4. The rounds counter only increments for COMPLETE rounds (all active arms
     sampled). A partial final round before budget exhaustion does not
     increment rounds, so DIEOResult.rounds is always accurate.
"""

import math
from dataclasses import dataclass, field

from neurips.config import ACTION_SPACES, LABEL_ARMS, ESC_PREFIX, BUDGET_B, DELTA
from neurips.agents.caller import call_llm


@dataclass
class DIEOResult:
    """
    Result of running DIOE at one node on one input.

    Fields
    ------
    action              : str   -- selected arm from A_s
    node                : str   -- which node ran this
    total_pulls         : int   -- total LLM calls made (= n in paper)
    rounds              : int   -- number of COMPLETE elimination rounds
    termination         : str   -- "elimination" | "budget_exhausted" | "single_arm"
    arm_pull_counts     : dict  -- counts[a] = # times LLM returned action a
    empirical_probs     : dict  -- p_hat[a] = counts[a] / total_pulls
    delta_label         : float -- empirical delta_label over active arms at termination
    delta_route         : float -- empirical delta_route over active esc arms at termination
    active_arms_history : list  -- active arm set at end of each complete round
    """
    action              : str
    node                : str
    total_pulls         : int
    rounds              : int
    termination         : str
    arm_pull_counts     : dict
    empirical_probs     : dict
    delta_label         : float = None
    delta_route         : float = None
    active_arms_history : list  = field(default_factory=list)


def run_dioe(
    node   : str,
    text   : str,
    budget : int   = BUDGET_B,
    delta  : float = DELTA,
) -> DIEOResult:
    """
    Run DIOE at node `node` on input `text`.

    Parameters
    ----------
    node   : "worker", "risk", or "legal"
    text   : the input text to classify
    budget : maximum LLM calls B (hard cap across all rounds)
    delta  : confidence parameter delta

    Returns
    -------
    DIEOResult with the selected action and full bandit statistics.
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
            response = call_llm(node, text)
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


def _empirical_probs(pull_counts: dict, total: int) -> dict:
    if total == 0:
        return {a: 0.0 for a in pull_counts}
    return {a: pull_counts[a] / total for a in pull_counts}


def _confidence_width(K_s: int, delta: float, n: int) -> float:
    """eps_n(delta, s) = sqrt( ln(2*K_s / delta) / (2*n) )  — Theorem 1."""
    if n == 0:
        return float("inf")
    return math.sqrt(math.log(2 * K_s / delta) / (2 * n))


def _empirical_gaps(
    p_hat        : dict,
    active_label : list,
    active_esc   : list,
) -> tuple:
    """
    Compute empirical gaps from Definition 4 over ACTIVE arms only.

    delta_label = max_{a in active_L} p_hat(a) - max_{a in active_E} p_hat(a)
    delta_route = max_{a in active_E} p_hat(a) - second_max_{a in active_E} p_hat(a)
                  (None if |active_E| <= 1)

    Using active arms (not all arms) gives the correct gap at termination:
    eliminated arms no longer compete and must not influence these values.
    """
    if not active_label or not active_esc:
        return None, None

    best_label = max(p_hat.get(a, 0.0) for a in active_label)
    esc_probs  = sorted([p_hat.get(a, 0.0) for a in active_esc], reverse=True)

    delta_label = best_label - esc_probs[0]
    delta_route = (esc_probs[0] - esc_probs[1]) if len(esc_probs) >= 2 else None

    return delta_label, delta_route


def _make_result(
    action      : str,
    node        : str,
    total_pulls : int,
    rounds      : int,
    termination : str,
    pull_counts : dict,
    p_hat       : dict,
    active_arms : set,
    history     : list,
    delta_label : float = None,
    delta_route : float = None,
) -> DIEOResult:
    return DIEOResult(
        action              = action,
        node                = node,
        total_pulls         = total_pulls,
        rounds              = rounds,
        termination         = termination,
        arm_pull_counts     = dict(pull_counts),
        empirical_probs     = dict(p_hat),
        delta_label         = delta_label,
        delta_route         = delta_route,
        active_arms_history = history,
    )
