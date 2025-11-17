import logging
from pathlib import Path
from InputParsing.InstanceParser import readInstance, writeInstance
import os
from Plotting.InstanceVisualizer import plot_random_cluster_costs, printInstanceToConsole, visualizeRuns, compareAlgorithmResults
from Optimization.Optimization import optimize, optimize_new
from Util.Randomizer import Randomizer
from pathlib import Path

DATASET_PATH = Path("Dataset")

# TODO: Code convention in Project: I suggest we do NOT modify parameterized instances, and instead only work on deep clones and return values (likely much easier for debugging later)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

# Intitialize the Randomizer Singleton
logging.info("Applying seed...")
Randomizer.setSeed(0)

# Read arbitrary instance
logging.info("Reading instances...")
gtsp_problems = [readInstance(path) for path in list(DATASET_PATH.rglob("*.tmp"))]

# Do some optimization magic
logging.info("Optimizing...")
#TODO test new code
algorithm_results = {
    "Stochastic Local Search": [],
    "Simulated Annealing": []
}

solutions = {
    "Stochastic Local Search": [],
    "Simulated Annealing": []
}

for problem in gtsp_problems:
    res = optimize_new(problem)

    for algo_name, (cost, solution, size) in res.items():
        algorithm_results[algo_name].append((cost, size))   # for plotting
        solutions[algo_name].append(solution)

#TODO old code
#data = []
#for problem in gtsp_problems:
 #   data.append([optimize(problem)[0],problem.dimension])

# Save the instance back
logging.info("Writing instance to File...")

# Make some plots
logging.info("Creating Plots...")
#visualizeRuns(data)
compareAlgorithmResults(
    ("Stochastic Local Search", algorithm_results["Stochastic Local Search"]),
    ("Simulated Annealing", algorithm_results["Simulated Annealing"])
)
# TODO: These are random plots that make no sense. Replace with something useful once you know what is useful here.
logging.info("Finished!")