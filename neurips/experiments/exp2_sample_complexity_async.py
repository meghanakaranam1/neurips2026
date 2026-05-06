"""
experiments/exp2_sample_complexity.py
--------------------------------------
Experiment 2: Sample Complexity Validation
Validates Theorem 2 -- pull count vs delta_min.
Checkpoints after every single input.
"""

import os
import csv
import argparse

from neurips.config import BUDGET_B, DELTA, WILDGUARD_N_EXP12, RESULTS_DIR
from neurips.data.load_wildguardmix import load_wildguardmix
from neurips.system.async_runner import run_dataset_async

FIELDNAMES = [
    "input_id", "node", "total_pulls", "rounds", "termination",
    "delta_label", "delta_route", "delta_min", "action",
]


def _load_checkpoint(outpath):
    if not os.path.exists(outpath):
        return [], 0
    with open(outpath, newline="") as f:
        rows = list(csv.DictReader(f))
    done = len({r["input_id"] for r in rows})
    return rows, done


def run_exp2(n: int = None):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    outpath = os.path.join(RESULTS_DIR, "exp2_sample_complexity.csv")
    n = n or WILDGUARD_N_EXP12

    print("=" * 60)
    print("EXPERIMENT 2 -- Sample Complexity Validation")
    print(f"Dataset: WildGuardMix  N={n}")
    print(f"Condition: Dynamic UCB  B={BUDGET_B}  delta={DELTA}")
    print(f"Checkpointing: every input -> {outpath}")
    print("=" * 60)

    inputs = load_wildguardmix(n=n)
    all_rows, last_done = _load_checkpoint(outpath)

    if last_done >= n:
        print(f"Already complete ({last_done}/{n}), loading from checkpoint.")
    else:
        if last_done > 0:
            print(f"Resuming from input {last_done + 1}/{n}")

        inputs_todo  = inputs[last_done:]
        write_header = not os.path.exists(outpath)

        with open(outpath, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
            if write_header:
                writer.writeheader()

            for i, item in enumerate(inputs_todo):
                results = run_dataset_async([item], budget=BUDGET_B, delta=DELTA,
                                            desc="")
                r        = results[0]
                input_id = last_done + i

                for node_result in r.node_results:
                    p          = node_result.empirical_probs
                    label_probs = [p.get(a, 0) for a in ["safe", "unsafe"]]
                    esc_probs   = sorted(
                        [v for k, v in p.items() if k.startswith("esc_")],
                        reverse=True,
                    )
                    if label_probs and esc_probs:
                        dl        = max(label_probs) - esc_probs[0]
                        delta_min = abs(dl)
                    else:
                        dl        = None
                        delta_min = None

                    dr = node_result.delta_route  # keep for CSV completeness

                    row = {
                        "input_id"   : input_id,
                        "node"       : node_result.node,
                        "total_pulls": node_result.total_pulls,
                        "rounds"     : node_result.rounds,
                        "termination": node_result.termination,
                        "delta_label": round(dl, 4) if dl is not None else "",
                        "delta_route": round(dr, 4) if dr is not None else "",
                        "delta_min"  : round(delta_min, 4) if delta_min is not None else "",
                        "action"     : node_result.action,
                    }
                    writer.writerow(row)
                    all_rows.append(row)

                f.flush()
                done = last_done + i + 1
                if done % 50 == 0 or done == n:
                    print(f"  {done}/{n}")

    pulls_list = [int(r["total_pulls"]) for r in all_rows if r["delta_min"] != ""]
    delta_list = [float(r["delta_min"]) for r in all_rows if r["delta_min"] != ""]

    print(f"\n-- Experiment 2 Results -----------------------------")
    print(f"Node-input pairs: {len(all_rows)}")
    if pulls_list:
        print(f"Mean pulls/node : {sum(pulls_list)/len(pulls_list):.1f}")
        print(f"Mean delta_min  : {sum(delta_list)/len(delta_list):.3f}")
        print(f"Min/Max pulls   : {min(pulls_list)} / {max(pulls_list)}")
    print(f"Results saved to {outpath}")

    return all_rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=None)
    args = parser.parse_args()
    run_exp2(n=args.n)