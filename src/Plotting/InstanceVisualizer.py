from collections import defaultdict
import heapq
from pathlib import Path
from typing import List, Tuple

import numpy as np

from Util.Dataclasses import GTSPInstance
import random

# terminal: pip install matplotlib
from matplotlib import pyplot as plt

from Util.Randomizer import Randomizer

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

