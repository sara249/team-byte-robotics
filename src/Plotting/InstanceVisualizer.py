import heapq
from typing import List, Tuple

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
    """
    Plots and compares the results from up to 4 algorithms.

    Each argument should be a tuple: (label, data)
      - label: str, name of the algorithm
      - data: List[Tuple], each tuple: (solutionCost, problemSize)
    """
    if len(algorithmData) == 0 or len(algorithmData) > 5:
        raise ValueError("Provide between 1 and 4 algorithms to compare.")

    plt.figure()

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
    plt.ylabel("Solution Cost/ Lower Bound Cost")
    #plt.ylim(0,10)
    plt.yscale("log")
    plt.title("Comparison of Algorithms on GTSP Instances")

    plt.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.10),
    )

    plt.tight_layout()
    plt.show()


