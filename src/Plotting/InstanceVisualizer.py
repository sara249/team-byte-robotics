from collections import defaultdict
import heapq
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import matplotlib.pyplot as plt
from Util.Randomizer import Randomizer
from typing import Sequence, Optional

from Util.Dataclasses import GTSPInstance

# terminal: pip install matplotlib

def visualizeRuns(stochasticLocalSearchData: List[Tuple]):
        solutionCostData = [d[0] for d in stochasticLocalSearchData]
        problemSizeData = [d[1] for d in stochasticLocalSearchData]

        plt.scatter(problemSizeData, solutionCostData, color="blue", label="Stochastic Local Search")

        plt.xlabel("Problem Size")
        plt.ylabel("Solution Cost")
        plt.title("GTSP solutions with Stochastic Local Search")
        plt.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.10),
        )

        plt.tight_layout()
        plt.show()


def printInstanceToConsole(instance: GTSPInstance):
        print(f"NAME: {instance.name}")
        print(f"TYPE: {instance.problem_type}")
        print(f"COMMENT: {instance.comment}")
        print(f"DIMENSION: {instance.dimension}")
        print(f"GTSP_SETS: {instance.gtsp_sets}")
        print(f"EDGE_WEIGHT_TYPE: {instance.edge_weight_type}")
        print(f"EDGE_WEIGHT_FORMAT: {instance.edge_weight_format}")
        print("EDGE_WEIGHT_SECTION")
        for row in instance.edge_weights:
            print(" ".join(str(x) for x in row))
        print("GTSP_SET_SECTION")
        for idx, cluster in enumerate(instance.gtsp_set_section):
            nodes = " ".join(str(x) for x in cluster)
            print(f"{idx+1} {nodes} -1")
        print("EOF")

def plot_random_cluster_costs(instance: GTSPInstance):
    clusters = range(1, instance.gtsp_sets + 1)
    values = [Randomizer.rand() for _ in clusters]

    plt.figure()
    plt.plot(list(clusters), values, marker='o')
    plt.xlabel("Cluster index")
    plt.ylabel("Random cost")
    plt.title(f"Random cost per cluster (Instance: {instance.name})")
    plt.show()

def compareAlgorithmResults(*algorithmData: Tuple[str, List[Tuple]]):

    if len(algorithmData) == 0 or len(algorithmData) > 5:
        raise ValueError("Provide between 1 and 5 algorithms to compare.")

    plt.figure(figsize=(8, 6))

    markers = ['o', 's', 'D', '^', "|"]
    colors = ['blue', 'green', 'red', 'orange', 'purple']

    for i, (label, data) in enumerate(algorithmData):
        solutionCostData = [d[0] for d in data]
        problemSizeData = [d[1] for d in data]

        plt.scatter(
            problemSizeData,
            solutionCostData,
            label=label,
            marker=markers[i],
            color=colors[i]
        )

    plt.xlabel("Problem Size")
    plt.ylabel("Normalized Solution Cost")
    plt.yscale("log")
    plt.title("Comparison of Algorithms on GTSP Instances")
    plt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.10))
    plt.tight_layout()
    plt.show()

color_map = {
    "GLNS": "#FFB83D",
    "Random Sampling": "#DC4BDC",
    "Random Search": "#87CEBF",
    "Simulated Annealing": "#F8634A",
    "Stochastic Local Search": "#33C1F2",
    "Gurobi": "#23A849",
}


def plot_simple_instance_lines(all_results):
    # assume all_results is non-empty and identical structure/order
    solvers = list(all_results[0].keys())
    n_runs = len(all_results)

    plt.figure(figsize=(8, 5))

    for algo in solvers:
        # matrix shape: (n_runs, n_instances)
        cost_matrix = np.array([[entry[0] for entry in res[algo]] for res in all_results])
        means = cost_matrix.mean(axis=0)
        stds = cost_matrix.std(axis=0, ddof=1)
        ci = 1.96 * stds / np.sqrt(n_runs)

        xs = np.arange(1, len(means) + 1)

        c = color_map.get(algo)
        plt.plot(xs, means, label=algo, color=c, linewidth=1.8)
        plt.fill_between(xs, means - ci, means + ci, color=c, alpha=0.2)

    plt.xlabel("Instance index")
    plt.ylabel("Normalized cost (log scale)")
    plt.yscale("log")
    plt.title("Average over runs (mean ± 95% CI)")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig(Path(__file__).parent)
    #plt.show()


def _sanitize_filename(s: str) -> str:
    """Make a string safe for filenames."""
    return s.replace(" ", "_").replace("–", "-").replace("→", "to")


def plot_energy_comparison(
    gtsp_energies,
    nb_energies,
    lb_sorted_indices=None,  # >>> CHANGE
    title="QUBO Energy Comparison",
    output_dir=None,
    show=True,
):
    if lb_sorted_indices is None:
        lb_sorted_indices = range(len(gtsp_energies))

    plt.figure()
    plt.plot(lb_sorted_indices, gtsp_energies, marker="o", label="Direct GTSP-QUBO")
    plt.plot(lb_sorted_indices, nb_energies, marker="x", label="Noon–Bean → TSP-QUBO")
    plt.xlabel("Instance index (sorted by lower bound)")
    plt.ylabel("QUBO Energy")
    plt.title(title)
    plt.legend()
    plt.grid(True)

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        filename = _sanitize_filename(title) + ".png"
        plt.savefig(output_dir / filename, dpi=300, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close()


def plot_cost_comparison(
    gtsp_costs,
    nb_costs,
    lower_bounds,
    lb_sorted_indices=None, 
    title="GTSP Cost Comparison",
    output_dir=None,
    show=True,
):
    if lb_sorted_indices is None:
        lb_sorted_indices = range(len(gtsp_costs))

    plt.figure()
    plt.plot(lb_sorted_indices, gtsp_costs, marker="o", label="Direct GTSP-QUBO")
    plt.plot(lb_sorted_indices, nb_costs, marker="x", label="Noon–Bean → TSP-QUBO")
    plt.plot(lb_sorted_indices, lower_bounds, linestyle="--", label="Lower Bound")
    plt.xlabel("Instance index (sorted by lower bound)")
    plt.ylabel("GTSP Tour Cost")
    plt.title(title)
    plt.legend()
    plt.grid(True)

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        filename = _sanitize_filename(title) + ".png"
        plt.savefig(output_dir / filename, dpi=300, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close()


def plot_classical_vs_quantum(
    classical_results,
    quantum_costs,
    lb_sorted_indices,
    output_dir,
    title,
    color_map=None,
    show=False,
):
    output_dir.mkdir(parents=True, exist_ok=True)

    n_runs = len(classical_results)
    solvers = list(classical_results[0].keys())

    plt.figure(figsize=(9, 5))

    # -------------------------
    # Classical solvers
    # -------------------------
    for algo in solvers:
        cost_matrix = np.array([
            [entry[0] for entry in run[algo]]
            for run in classical_results
        ])

        means = cost_matrix.mean(axis=0)
        stds = cost_matrix.std(axis=0, ddof=1)
        ci = 1.96 * stds / np.sqrt(n_runs)

        xs = lb_sorted_indices
        color = color_map.get(algo) if color_map else None

        plt.plot(xs, means, label=f"{algo} (classical)", color=color, linewidth=1.8)
        plt.fill_between(xs, means - ci, means + ci, color=color, alpha=0.2)

    # -------------------------
    # Quantum solvers
    # -------------------------
    for q_algo, costs in quantum_costs.items():
        xs = lb_sorted_indices
        plt.plot(
            xs,
            costs,
            linestyle="--",
            linewidth=2.5,
            label=f"{q_algo} (quantum)",
        )

    plt.xlabel("Instance index (sorted by lower bound)")
    plt.ylabel("Normalized cost")
    #plt.yscale("log")
    plt.title(title)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()

    filename = title.replace(" ", "_") + ".png"
    plt.savefig(output_dir / filename, dpi=300, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close()


