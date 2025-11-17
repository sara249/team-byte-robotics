import logging
from pathlib import Path

from InputParsing.InstanceParser import readInstance, writeInstance

import os

from Plotting.InstanceVisualizer import plot_random_cluster_costs, printInstanceToConsole, visualizeRuns
from Optimization.Optimization import *
from Util.Randomizer import Randomizer


def collect_tmp_oswalk(folder: Path):
    out = []
    for root, dirs, files in os.walk(folder):
        for f in files:
            if f.endswith(".tmp"):
                out.append(Path(root) / f)
    return out
# TODO: Code convention in Project: I suggest we do NOT modify parameterized instances, and instead only work on deep clones and return values (likely much easier for debugging later)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

# Intitialize the Randomizer Singleton
logging.info("Applying seed...")
Randomizer.setSeed(0)

# Read arbitrary instance
logging.info("Reading instances...")
gtsp_problems = [readInstance(path) for path in collect_tmp_oswalk(DATASET_PATH)]
gtsp_problems = [readInstance("C:/Users/Melinda/Documents/QPC_Robotics/team-byte-robotics/Dataset/GTSP_asymmetric/4br17.gtsp/TSP_to_GTSP.tmp")]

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