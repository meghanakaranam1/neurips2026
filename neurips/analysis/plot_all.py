"""
analysis/plot_all.py
---------------------
Generate all paper figures from saved CSV results.

Reads from:  results/exp1_path_length.csv
             results/exp2_sample_complexity.csv
             results/exp3_regret_curves_wildguardmix.csv
             results/exp3_regret_curves_toxicchat.csv
             results/exp3_regret_curves_wildjailbreak.csv
             results/exp3_regret_curves_aegis.csv

Saves SVG + PNG to: figures/

Usage:
    python -m neurips.analysis.plot_all
"""

import os
import csv
import collections

from neurips.config import RESULTS_DIR, FIGURES_DIR, BUDGET_B, DELTA

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    _HAS_MPL = True
except ImportError:
    _HAS_MPL = False


def _read_csv(path: str) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _save(fig, outdir: str, name: str):
    for ext in ("svg", "png"):
        path = os.path.join(outdir, f"{name}.{ext}")
        fig.savefig(path, dpi=300, bbox_inches="tight")
        print(f"  Saved {path}")
    plt.close(fig)


def plot_exp1(rows: list[dict], outdir: str):
    tau_values = [int(r["tau"]) for r in rows]
    tau_dist   = collections.Counter(tau_values)
    n          = len(tau_values)
    mean_tau   = sum(tau_values) / n

    fig, ax = plt.subplots(figsize=(5, 3.5))

    taus   = [1, 2, 3]
    fracs  = [tau_dist.get(t, 0) / n for t in taus]
    labels = ["Worker only\n(τ=1)", "Worker→Risk\n(τ=2)", "Worker→Risk→Legal\n(τ=3)"]

    bars = ax.bar(taus, fracs, color="#4C72B0", edgecolor="white", width=0.5)

    for bar, frac in zip(bars, fracs):
        if frac > 0.001:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f"{frac*100:.1f}%", ha="center", va="bottom", fontsize=9)

    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_xticks(taus)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Fraction of inputs")
    ax.set_title(f"Exp 1 — Path Length Distribution (Dynamic UCB)\n"
                 f"E[τ]={mean_tau:.2f}  vs  τ_max=3  (N={n})")
    ax.set_ylim(0, 1.1)
    ax.axvline(mean_tau, color="#DD8452", linestyle="-", linewidth=2,
               label=f"E[τ] = {mean_tau:.2f}")
    ax.legend(fontsize=8)
    plt.tight_layout()
    _save(fig, outdir, "exp1_path_length")


def plot_exp2(rows: list[dict], outdir: str):
    node_colors = {"worker": "#4C72B0", "risk": "#DD8452", "legal": "#55A868"}
    K_s = {"worker": 5, "risk": 4, "legal": 3}

    by_node = collections.defaultdict(lambda: {"deltas": [], "pulls": []})
    for r in rows:
        if r.get("delta_min") in ("", None):
            continue
        if r.get("termination") == "budget_exhausted":
            continue
        dm = float(r["delta_min"])
        if dm <= 0:
            continue
        by_node[r["node"]]["deltas"].append(dm)
        by_node[r["node"]]["pulls"].append(int(r["total_pulls"]))

    if not by_node:
        print("  Skipping exp2 plot (no delta_min values)")
        return

    fig, ax = plt.subplots(figsize=(6, 4))

    all_pulls = []
    for node, data in sorted(by_node.items()):
        deltas = np.array(data["deltas"])
        pulls  = np.array(data["pulls"])
        all_pulls.extend(data["pulls"])

        ax.scatter(deltas, pulls, alpha=0.4, s=15,
                   color=node_colors.get(node, "gray"), label=node)

        k = K_s.get(node, 5)
        x = np.linspace(max(deltas.min(), 0.02), 1.0, 200)
        y = 8 * k * np.log(2 * k / DELTA) / (x ** 2)
        med_d = np.median(deltas)
        med_p = np.median(pulls)
        y_at_med = 8 * k * np.log(2 * k / DELTA) / (med_d ** 2)
        scale    = med_p / y_at_med if y_at_med > 0 else 1.0
        y_capped = np.minimum(y * scale, BUDGET_B)
        ax.plot(x, y_capped, "--",
                color=node_colors.get(node, "gray"),
                linewidth=1.6, alpha=0.8,
                label=f"{node} theory $\\propto 1/\\Delta^2$")

    ax.set_ylim(0, max(all_pulls) * 1.15)

    ax.set_xlabel("$\\Delta_{\\min}$ (empirical gap at termination)")
    ax.set_ylabel("Total pulls at node")
    ax.set_title(f"Exp 2 — Sample Complexity vs Gap (Theorem 2)\n"
                 f"B={BUDGET_B}, δ={DELTA}")
    ax.legend(fontsize=7)
    plt.tight_layout()
    _save(fig, outdir, "exp2_sample_complexity")


def _plot_exp3_ax(ax, rows: list[dict], tag: str):
    """Plot a single exp3 dataset onto an existing axis."""
    conditions = {
        "majority_vote_n5" : ("Majority Vote n=5",        "#DD8452", "--"),
        "fixed_ucb_b100"   : (f"Fixed UCB B={BUDGET_B}",  "#55A868", "-."),
        "dynamic_ucb_b100" : (f"Dynamic UCB B={BUDGET_B}","#4C72B0", "-"),
    }

    for cond, (label, color, ls) in conditions.items():
        cond_rows = sorted(
            [r for r in rows if r["condition"] == cond],
            key=lambda r: int(r["episode"]),
        )
        if not cond_rows:
            continue
        episodes = [int(r["episode"])           for r in cond_rows]
        errors   = [int(r["cumulative_errors"]) for r in cond_rows]
        ax.plot(episodes, errors, linestyle=ls, color=color,
                label=label, linewidth=1.8)

    display_names = {
        "wildguardmix" : "WildGuardMix",
        "toxicchat"    : "ToxicChat",
        "wildjailbreak": "WildJailbreak",
        "aegis"        : "Aegis",
    }
    n = len({r["episode"] for r in rows if r["condition"] == "dynamic_ucb_b100"} or
            {r["episode"] for r in rows})
    title = f"{display_names.get(tag, tag)} (N={n:,})"
    ax.set_title(title, fontsize=14)
    ax.set_xlabel("Episode T", fontsize=13)
    ax.set_ylabel("Cumulative errors R(T)", fontsize=13)
    ax.tick_params(axis='both', labelsize=12)


def plot_exp3_combined(dataset_rows: dict, outdir: str):
    """Plot all four datasets in a 2x2 grid."""
    tags = ["wildguardmix", "toxicchat", "wildjailbreak", "aegis"]

    if not dataset_rows:
        print("  Skipping exp3 combined (no datasets found)")
        return

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()

    for i, tag in enumerate(tags):
        ax = axes[i]
        if tag in dataset_rows:
            _plot_exp3_ax(ax, dataset_rows[tag], tag)
        else:
            ax.set_visible(False)

    # Shared legend from first subplot
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3,
               fontsize=13, bbox_to_anchor=(0.5, -0.02))

    fig.suptitle(f"Exp 3 — Regret Curves  B={BUDGET_B}, δ={DELTA}",
                 fontsize=14, y=1.01)
    plt.tight_layout()
    _save(fig, outdir, "exp3_regret_curves_combined")


def plot_all():
    if not _HAS_MPL:
        raise ImportError("Run: pip install matplotlib numpy")

    os.makedirs(FIGURES_DIR, exist_ok=True)
    print("Generating figures...")

    # Exp 1
    p1 = os.path.join(RESULTS_DIR, "exp1_path_length.csv")
    if os.path.exists(p1):
        plot_exp1(_read_csv(p1), FIGURES_DIR)
    else:
        print(f"  Skipping exp1 (not found: {p1})")

    # Exp 2
    p2 = os.path.join(RESULTS_DIR, "exp2_sample_complexity.csv")
    if os.path.exists(p2):
        rows2 = _read_csv(p2)
        if rows2 and "delta_min" in rows2[0]:
            plot_exp2(rows2, FIGURES_DIR)
        else:
            print(f"  Skipping exp2 (wrong schema)")
    else:
        print(f"  Skipping exp2 (not found: {p2})")

    # Exp 3 — collect all datasets
    dataset_paths = {
        "wildguardmix" : "exp3_regret_curves_wildguardmix.csv",
        "toxicchat"    : "exp3_regret_curves_toxicchat.csv",
        "wildjailbreak": "exp3_regret_curves_wildjailbreak.csv",
        "aegis"        : "exp3_regret_curves_aegis.csv",
    }

    dataset_rows = {}
    for tag, fname in dataset_paths.items():
        path = os.path.join(RESULTS_DIR, fname)
        if os.path.exists(path):
            dataset_rows[tag] = _read_csv(path)
        else:
            print(f"  Skipping exp3-{tag} (not found: {path})")

    # Combined 2x2 figure
    if dataset_rows:
        plot_exp3_combined(dataset_rows, FIGURES_DIR)

    print("Done.")


if __name__ == "__main__":
    plot_all()