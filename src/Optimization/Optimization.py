import copy
import heapq
import time
import yaml

#from Constants import DATASET_PATH
from AlgorithmMap import ALGO_MAP

from Util.Dataclasses import GTSPInstance
from Plotting.PlotsWandb import initialize_run_wandb
from Util.Normalizer import calculateLowerBoundSolutionCost

# Load config once
with open("config.yml") as f:
    config = yaml.safe_load(f)

# Select algorithms to run based on config
ALGORITHMS = {name: ALGO_MAP[name] for name in config["algorithms"]}

# Prepare storage
algorithm_results = {algo: [] for algo in ALGO_MAP.keys()}
solutions = {algo: [] for algo in ALGO_MAP.keys()}


def optimize(gtsp_problems):
    for algo_name, algo_func in ALGORITHMS.items():
        # Initialize a run for this algorithm
        run = initialize_run_wandb(config, algo_name)
        t0 = time.time() 

        for problem in gtsp_problems:
            lowerBound = calculateLowerBoundSolutionCost(problem)
            inst_copy = copy.deepcopy(problem)

            # Special case for GLNS (needs filepath)
            if algo_name == "GLNS":
                cost, sol = algo_func(inst_copy.filepath, config, run, t0)
            else:
                cost, sol = algo_func(inst_copy, config, run, t0)

            normalized_cost = cost / lowerBound

            # Log to WandB
            #log_data_alg(run, algo_name, problem, problem.dimension, normalized_cost)

            # Store locally
            algorithm_results[algo_name].append((normalized_cost, problem.dimension))
            solutions[algo_name].append(sol)

        # Finish the run for this algorithm
        run.finish()
    return algorithm_results