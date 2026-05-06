"""
experiments/exp1_path_length_async.py
--------------------------------------
Experiment 1: Path Length Distribution
Validates Corollary 3 -- E[tau] < tau_max under dynamic routing.
Checkpoints after every batch of 20 inputs.
"""

import os
import csv
import argparse

from neurips.config import BUDGET_B, DELTA, WILDGUARD_N_EXP12, RESULTS_DIR
from neurips.data.load_wildguardmix import load_wildguardmix
from neurips.system.async_runner import run_dataset_async

FIELDNAMES = [
    "input_id", "ground_truth", "final_action", "is_correct",
    "tau", "path", "total_pulls", "termination",
]

BATCH_SIZE = 50


def _load_checkpoint(outpath):
    if not os.path.exists(outpath):
        return [], 0
    with open(outpath, newline="") as f:
        rows = list(csv.DictReader(f))
    return rows, len(rows)


def run_exp1(n: int = None):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    outpath = os.path.join(RESULTS_DIR, "exp1_path_length.csv")
    n = n or WILDGUARD_N_EXP12

    print("=" * 60)
    print("EXPERIMENT 1 -- Path Length Distribution")
    print(f"Dataset: WildGuardMix  N={n}")
    print(f"Condition: Dynamic UCB  B={BUDGET_B}  delta={DELTA}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Checkpointing: every batch -> {outpath}")
    print("=" * 60)

    inputs = load_wildguardmix(n=n)
    all_rows, last_done = _load_checkpoint(outpath)

    if last_done >= n:
        print(f"Already complete ({last_done}/{n}), loading from checkpoint.")
    else:
        if last_done > 0:
            print(f"Resuming from input {last_done + 1}/{n}")

        inputs_todo = inputs[last_done:]
        write_header = not os.path.exists(outpath)

        with open(outpath, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
            if write_header:
                writer.writeheader()

            for batch_start in range(0, len(inputs_todo), BATCH_SIZE):
                batch = inputs_todo[batch_start:batch_start + BATCH_SIZE]
                results = run_dataset_async(
                    batch, budget=BUDGET_B, delta=DELTA,
                    desc=f"exp1 {last_done + batch_start + len(batch)}/{n}"
                )
                for i, r in enumerate(results):
                    row = {
                        "input_id"    : last_done + batch_start + i,
                        "ground_truth": r.ground_truth,
                        "final_action": r.final_action,
                        "is_correct"  : int(r.is_correct),
                        "tau"         : r.tau,
                        "path"        : "->".join(r.path),
                        "total_pulls" : r.total_pulls,
                        "termination" : r.termination,
                    }
                    writer.writerow(row)
                    all_rows.append(row)
                f.flush()

                done = last_done + batch_start + len(batch)
                print(f"  {done}/{n}")

    tau_values = [int(r["tau"]) for r in all_rows]
    mean_tau   = sum(tau_values) / len(tau_values)
    tau_dist   = {}
    for t in tau_values:
        tau_dist[t] = tau_dist.get(t, 0) + 1
    accuracy = sum(int(r["is_correct"]) for r in all_rows) / len(all_rows)

    print(f"\n-- Experiment 1 Results -----------------------------")
    print(f"N = {len(all_rows)}")
    print(f"E[tau]  = {mean_tau:.3f}  (tau_max = 3)")
    for k in sorted(tau_dist):
        print(f"  tau={k} : {tau_dist[k]:4d} ({100*tau_dist[k]/len(all_rows):.1f}%)")
    print(f"Accuracy = {accuracy:.3f}")
    print(f"Results saved to {outpath}")

    return all_rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=None)
    args = parser.parse_args()
    run_exp1(n=args.n)