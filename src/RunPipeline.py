import copy
import logging
import os
from pathlib import Path
import csv
from InputParsing.InstanceParser import readInstance, writeInstance
from Plotting.InstanceVisualizer import compareAlgorithmResults
from Optimization.Optimization import optimize_new
from Util.ConfigLoader import load_config
from Util.Randomizer import Randomizer

from AlgorithmMap import ALGO_MAP

# Load variables from config.yml
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
config = load_config()

# Initialize the Randomizer Singleton
logging.info("Applying seed...")
Randomizer.setSeed(config.get("seed", 0))

# Read all instances
logging.info("Reading instances...")
dataset_path = Path(config["dataset_path"])
gtsp_problems = [readInstance(path) for path in dataset_path.rglob("*.tmp")]

# Prepare storage
algorithm_results = {algo: [] for algo in ALGO_MAP.keys()}
solutions = {algo: [] for algo in ALGO_MAP.keys()}

# Optimize each instance
logging.info("Optimizing instances...")
for problem in gtsp_problems:
    res = optimize_new(problem, config)
    
    for algo_name, (normalized_cost, solution, size) in res.items():
        algorithm_results[algo_name].append((normalized_cost, size))
        solutions[algo_name].append(solution)

# Save solutions and results
logging.info("Saving solutions and results...")

# Plot results
logging.info("Creating comparison plots...")
compareAlgorithmResults(*[
    (algo_name, algorithm_results[algo_name]) 
    for algo_name in ALGO_MAP.keys()
])

logging.info("Finished!")
