import logging
from pathlib import Path
from src.Constants import DATASET_PATH
from src.InputParsing.InstanceParser import readInstance, writeInstance

import os

from src.Plotting.InstanceVisualizer import plot_random_cluster_costs, printInstanceToConsole, visualizeRuns
from src.Optimization.Optimization import optimize, optimizeRandSearch
from src.Util.Randomizer import Randomizer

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
data = []
for problem in gtsp_problems:
    data.append([optimizeRandSearch(problem)[0],problem.dimension])

# Save the instance back
logging.info("Writing instance to File...")

# Make some plots
logging.info("Creating Plots...")
visualizeRuns(data)
# TODO: These are random plots that make no sense. Replace with something useful once you know what is useful here.
logging.info("Finished!")