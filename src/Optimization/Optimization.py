import copy
import heapq
import yaml

#from Constants import DATASET_PATH
from AlgorithmMap import ALGO_MAP

from Optimization.LocalSearch import stochasticLocalSearch
from Optimization.SimulatedAnnealing import simulatedAnnealing
#from  Optimization.GLNS import gLargeNeighborhoodSearch
from Util.Dataclasses import GTSPInstance
from Optimization.RandomSearch import randomSearch, OneShotRandom

# Load config once
with open("config.yml") as f:
    config = yaml.safe_load(f)

# Select algorithms to run based on config
ALGORITHMS = {name: ALGO_MAP[name] for name in config["algorithms"]}

def optimize_new(instance, config):
    results = {}
    lowerBound = calculateLowerBoundSolutionCost(instance)

    for algo_name, algo_func in ALGORITHMS.items():
        inst_copy = copy.deepcopy(instance)

        # Special case for GLNS (needs filepath)
        if algo_name == "GLNS":
            cost, sol = algo_func(inst_copy.filepath, config)
        else:
            cost, sol = algo_func(inst_copy, config)

        # Store normalized cost, solution, and instance dimension
        results[algo_name] = (cost / lowerBound, sol, instance.dimension)

    return results

def calculateLowerBoundSolutionCost(instance: GTSPInstance) -> int:
    interClusterEdges =[]
    for cluster in instance.gtsp_set_section:
        for node in cluster:
            for value in instance.edge_weights[node-1]:
                if value > 0:
                    interClusterEdges.append(value)

    return sum(list(heapq.nsmallest(instance.gtsp_sets - 1, interClusterEdges)))