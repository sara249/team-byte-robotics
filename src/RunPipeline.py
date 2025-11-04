from pathlib import Path
from src.InputParsing.InstanceParser import readInstance, writeInstance

import os

from src.Plotting.InstanceVisualizer import plot_random_cluster_costs, printInstanceToConsole
from src.Optimization.OptimizationLoop import *
from src.Util.Randomizer import Randomizer

# TODO: Code convention in Project: I suggest we do NOT modify parameterized instances, and instead only work on deep clones and return values (likely much easier for debugging later)

# Intitialize the Randomizer Singleton
Randomizer.seed(0)

# Read arbitrary instance
instanceFilePath = Path(os.getcwd()).parent / "Dataset" / "DemoInstanceFile.tmp"
instance = readInstance(instanceFilePath)

# Do some optimization magic
optimize(instance)

# Save the instance back
# TODO: Add Randomizer singleton
# TODO: Write everything back with the seed as prefix: <seed>_filename.tmp
writeInstance(instance, Path(os.getcwd()).parent / "Dataset" / "TestWriteback.tmp")

# Make some plots
# TODO: These are random plots that make no sense. Replace with something useful once you know what is useful here.
plot_random_cluster_costs(instance)
printInstanceToConsole(instance)