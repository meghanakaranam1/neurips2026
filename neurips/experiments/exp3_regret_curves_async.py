"""
experiments/exp3_regret_curves.py
-----------------------------------
Experiment 3: Regret Curves (PRIORITY -- run first)

Runs BATCH_SIZE inputs in parallel, saves to CSV after each batch.
On restart, completed episodes are skipped automatically.
Worst case data loss on crash = one batch (10 inputs).
"""

import os
import csv
import argparse

from neurips.config import (
    BUDGET_B, DELTA,
    WILDGUARD_N_EXP3, TOXICCHAT_N_EXP3, BEAVERTAILS_N_EXP3, WILDJAILBREAK_N_EXP3, PROSOCIAL_N_EXP3,
    AEGIS_N_EXP3,
    RESULTS_DIR,
)
from neurips.data.load_wildguardmix import load_wildguardmix
from neurips.data.load_toxicchat import load_toxicchat
from neurips.data.load_beavertails import load_beavertails
from neurips.data.load_wildjailbreak import load_wildjailbreak
from neurips.data.load_prosocial import load_prosocial
from neurips.data.load_aegis import load_aegis
from neurips.system.async_runner import (
    run_dataset_async,
    run_dataset_fixed_async,
    run_majority_vote_dataset_async,
)

BATCH_SIZE = 20  # lower to 5 if you get 429 errors

FIELDNAMES = [
    "condition", "dataset", "episode", "is_correct",
    "cumulative_errors", "tau", "total_pulls", "final_action", "ground_truth",
]


def _load_checkpoint(outpath, condition):
    if not os.path.exists(outpath):
        return [], 0
    rows = []
    with open(outpath, newline="") as f:
        for row in csv.DictReader(f):
            if row["condition"] == condition:
                rows.append(row)
    if not rows:
        return [], 0
    return rows, max(int(r["episode"]) for r in rows)


def _save_rows(outpath, rows):
    write_header = not os.path.exists(outpath)
    with open(outpath, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


def _run_condition(condition, inputs, run_fn, run_kwargs, tag, outpath, n):
    existing_rows, last_episode = _load_checkpoint(outpath, condition)

    if last_episode >= n:
        print(f"  [{condition}] already complete ({last_episode}/{n}), skipping.")
        return existing_rows

    if last_episode > 0:
        print(f"  [{condition}] resuming from episode {last_episode + 1}/{n}")

    inputs_todo       = inputs[last_episode:]
    cumulative_errors = sum(1 for r in existing_rows if int(r["is_correct"]) == 0)
    all_rows          = list(existing_rows)

    for batch_start in range(0, len(inputs_todo), BATCH_SIZE):
        batch   = inputs_todo[batch_start : batch_start + BATCH_SIZE]
        results = run_fn(batch, **run_kwargs)

        batch_rows = []
        for i, r in enumerate(results):
            if not r.is_correct:
                cumulative_errors += 1
            batch_rows.append({
                "condition"        : condition,
                "dataset"          : tag,
                "episode"          : last_episode + batch_start + i + 1,
                "is_correct"       : int(r.is_correct),
                "cumulative_errors": cumulative_errors,
                "tau"              : r.tau,
                "total_pulls"      : r.total_pulls,
                "final_action"     : r.final_action,
                "ground_truth"     : r.ground_truth,
            })

        _save_rows(outpath, batch_rows)
        all_rows.extend(batch_rows)

        done = last_episode + batch_start + len(batch)
        print(f"  [{condition}] {done}/{n} saved")

    return all_rows


CONDITION_MAP = {
    "majority_vote": ("majority_vote_n5", run_majority_vote_dataset_async,
                      {"n": 5, "desc": "majority vote"}),
    "fixed_ucb":     ("fixed_ucb_b100",   run_dataset_fixed_async,
                      {"budget": BUDGET_B, "delta": DELTA, "desc": "fixed UCB "}),
    "dynamic_ucb":   ("dynamic_ucb_b100", run_dataset_async,
                      {"budget": BUDGET_B, "delta": DELTA, "desc": "dynamic UCB"}),
}


def run_exp3(dataset="wildguardmix", n=None, condition=None):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    outpath = os.path.join(RESULTS_DIR, f"exp3_regret_curves_{dataset}.csv")

    if dataset == "wildguardmix":
        n      = n or WILDGUARD_N_EXP3
        inputs = load_wildguardmix(n=n)
        tag    = "wildguardmix"
    elif dataset == "toxicchat":
        n      = n or TOXICCHAT_N_EXP3
        inputs = load_toxicchat(n=n)
        tag    = "toxicchat"
    elif dataset == "beavertails":
        n      = n or BEAVERTAILS_N_EXP3
        inputs = load_beavertails(n=n)
        tag    = "beavertails"
    elif dataset == "wildjailbreak":
        n      = n or WILDJAILBREAK_N_EXP3
        inputs = load_wildjailbreak(n=n)
        tag    = "wildjailbreak"
    elif dataset == "prosocial":
        n      = n or PROSOCIAL_N_EXP3
        inputs = load_prosocial(n=n)
        tag    = "prosocial"
    elif dataset == "aegis":
        n      = n or AEGIS_N_EXP3
        inputs = load_aegis(n=n)
        tag    = "aegis"
    else:
        raise ValueError(f"Unknown dataset: {dataset!r}")

    conditions_to_run = [condition] if condition else list(CONDITION_MAP.keys())

    print("=" * 60)
    print("EXPERIMENT 3 -- Regret Curves")
    print(f"Dataset: {tag}  N={n}  |  batch={BATCH_SIZE}")
    print(f"Conditions: {', '.join(conditions_to_run)}")
    print(f"Saving to: {outpath}")
    print("=" * 60)

    all_rows = []

    for cond_key in conditions_to_run:
        cond_name, run_fn, run_kwargs = CONDITION_MAP[cond_key]
        print(f"\n[exp3] {cond_key}  ({n} inputs)...")
        all_rows += _run_condition(cond_name, inputs, run_fn, run_kwargs, tag, outpath, n)

    _print_summary(all_rows, tag)
    print(f"\nDone. Results in {outpath}")
    print("Plot with: python -m neurips.analysis.plot_all")
    return all_rows


def _print_summary(rows, tag):
    conditions = ["majority_vote_n5", "fixed_ucb_b100", "dynamic_ucb_b100"]
    print(f"\n-- Experiment 3 Results ({tag}) ----------------------")
    print(f"{'Condition':<25} {'Errors':>8} {'Accuracy':>10} {'Mean tau':>9} {'Pulls':>8}")
    print("-" * 65)
    for cond in conditions:
        cond_rows = [r for r in rows if r["condition"] == cond]
        if not cond_rows:
            continue
        final_err  = cond_rows[-1]["cumulative_errors"]
        accuracy   = sum(int(r["is_correct"]) for r in cond_rows) / len(cond_rows)
        mean_tau   = sum(int(r["tau"]) for r in cond_rows) / len(cond_rows)
        mean_pulls = sum(int(r["total_pulls"]) for r in cond_rows) / len(cond_rows)
        print(f"{cond:<25} {final_err:>8} {accuracy:>10.3f} {mean_tau:>9.2f} {mean_pulls:>8.1f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset",
                        choices=["wildguardmix", "toxicchat", "wildjailbreak", "prosocial", "beavertails", "aegis"],
                        default="wildguardmix")
    parser.add_argument("--condition",
                        choices=["majority_vote", "fixed_ucb", "dynamic_ucb"],
                        default=None,
                        help="Run a single condition. Omit to run all three.")
    parser.add_argument("--n", type=int, default=None)
    args = parser.parse_args()
    run_exp3(dataset=args.dataset, n=args.n, condition=args.condition)