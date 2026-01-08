import copy
import heapq
from pathlib import Path
import time
import yaml

#from Constants import DATASET_PATH
from Util.AlgorithmMap import ALGO_MAP
from Plotting.InstanceVisualizer import plot_simple_instance_lines

from Util.Dataclasses import GTSPInstance
from Plotting.LogWandb import initialize_run_wandb
from Util.Normalizer import calculateLowerBoundSolutionCost

# Load config once
with open(Path(__file__).parent.parent.parent / "config.yml") as f:
    config = yaml.safe_load(f)



def optimize(gtsp_problems):
    # Select algorithms to run based on config
    ALGORITHMS = {name: ALGO_MAP[name] for name in config["algorithms"]}

    # Prepare storage
    algorithm_results = {algo: [] for algo in ALGO_MAP.keys()}
    solutions = {algo: [] for algo in ALGO_MAP.keys()}

    for algo_name, algo_func in ALGORITHMS.items():
        group = config["group"]
        run = initialize_run_wandb(config, algo_name, group)
        t0 = time.time() 

        for problem in gtsp_problems[:20]:
            #if problem.dimension > 50:
                #continue
            lowerBound = calculateLowerBoundSolutionCost(problem)
            inst_copy = copy.deepcopy(problem)

            # Special case for GLNS (needs filepath)
            # if algo_name == "GLNS":
            #     cost, sol = algo_func(inst_copy.filepath)
            # else:
            #     cost, sol = algo_func(inst_copy, config, run, t0)
            cost, sol = algo_func(inst_copy, config, run, t0)

            normalized_cost = cost  / lowerBound

            algorithm_results[algo_name].append((normalized_cost, problem.dimension))
            solutions[algo_name].append(sol)

        # Finish the run for this algorithm

        run.finish()

    return algorithm_results