from pathlib import Path

import matplotlib.pyplot as plt
from collections import defaultdict


def plot_normalized_costs(results):
    """
    Plots normalized cost (cost / lower_bound) per instance,
    grouped by solver.
    """

    # --------------------------------------------------
    # Group results by solver
    # --------------------------------------------------
    by_solver = defaultdict(list)

    for r in results:
        if not r.get("valid", False):
            continue
        if r.get("normalized_cost") is None:
            continue

        by_solver[r["solver"]].append(r["normalized_cost"])

    # --------------------------------------------------
    # Plot
    # --------------------------------------------------
    plt.figure(figsize=(8, 4))

    for solver, values in by_solver.items():
        x = list(range(len(values)))
        plt.plot(x, values, marker="o", label=solver)

    plt.axhline(1.0, linestyle="--", linewidth=1)

    plt.xlabel("Instance index (sorted by LB)")
    plt.ylabel("Cost / Lower Bound")
    plt.title("GTSP Solver Comparison (normalized)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    import os
    os.makedirs(Path(__file__).parent/"plots/", exist_ok=True)
    plt.savefig(Path(__file__).parent/"plots/normalized_costs.svg")
    plt.show()
