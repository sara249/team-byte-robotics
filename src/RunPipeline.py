import os, sys
os.environ["JULIA_BINDIR"] = "/opt/julia-1.10.10/bin"

print("=== DEBUG ===")
print("sys.executable:", sys.executable)
print("cwd:", os.getcwd())
print("sys.path[0:5]:", sys.path[0:5])
print("JULIA_BINDIR:", os.environ.get("JULIA_BINDIR"))
print("PYTHON:", os.environ.get("PYTHON"))
print("=============")

os.environ["JULIA_BINDIR"] = "/opt/julia-1.10.10/bin"

import logging
from pathlib import Path
from InputParsing.InstanceParser import readInstance, writeInstance

import os
from Plotting.InstanceVisualizer import plot_random_cluster_costs, printInstanceToConsole, visualizeRuns, compareAlgorithmResults
from Optimization.Optimization import optimize_new
from Util.GenerateBenchmarks import generateRandomGTSP
from Util.Randomizer import Randomizer
from pathlib import Path

from Constants import ASYMMETRIC_PATH, DATASET_PATH, RANDOM_SAMPLED_INSTANCES

# TODO: Code convention in Project: I suggest we do NOT modify parameterized instances, and instead only work on deep clones and return values (likely much easier for debugging later)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

# Intitialize the Randomizer Singleton
logging.info("Applying seed...")
Randomizer.setSeed(0)

# Read arbitrary instance
logging.info("Reading instances...")
files = list(RANDOM_SAMPLED_INSTANCES.rglob("*.tmp"))
gtsp_problems = [readInstance(path) for path in files]
#gtsp_problems = [generateRandomGTSP() for i in range(150)]

# Do some optimization magic
logging.info("Optimizing...")
#TODO test new code
algorithm_results = {
    "Stochastic Local Search": [],
    "Simulated Annealing": [],
    "GLNS": [],
    "Random Search": [],
    "Random Sampling": []
}

solutions = {
    "Stochastic Local Search": [],
    "Simulated Annealing": [],
    "GLNS": [],
    "Random Search": [],
    "Random Sampling": []
}

for problem in gtsp_problems:
    res = optimize_new(problem)

    for algo_name, (cost, solution, size) in res.items():
        algorithm_results[algo_name].append((cost, size))
        solutions[algo_name].append(solution)


# Save the instance back
logging.info("Writing instance to File...")

# Make some plots
logging.info("Creating Plots...")
compareAlgorithmResults(
    ("Stochastic Local Search", algorithm_results["Stochastic Local Search"]),
    ("Simulated Annealing", algorithm_results["Simulated Annealing"]),
    ("GLNS", algorithm_results["GLNS"]),
    ("Random Search", algorithm_results["Random Search"]),
    ("Random Sampling", algorithm_results["Random Sampling"])
)
# TODO: These are random plots that make no sense. Replace with something useful once you know what is useful here.
logging.info("Finished!")