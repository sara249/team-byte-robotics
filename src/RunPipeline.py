import logging
from pathlib import Path

from InputParsing.InstanceParser import readInstance, readInstanceAlternative
from Optimization.Optimization import optimize
from Plotting.InstanceVisualizer import plot_simple_instance_lines
from Plotting.LogWandb import log_table
from Util.ConfigLoader import load_config
from Util.Normalizer import calculateLowerBoundSolutionCost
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
#dataset_path = Path(__file__).parent.parent / "Dataset/GTSPLIB/GTSP_symmetric" #### symmetric
dataset_path = Path(__file__).parent.parent / "Dataset/GTSPLIB/GTSP_asymmetric" #### asymmetric
#dataset_path = Path(__file__).parent.parent / "Dataset/RandomSampled" #### random
gtsp_problems = [readInstanceAlternative(path) for path in dataset_path.rglob("*.tmp") if readInstanceAlternative(path) is not None]
# gtsp_problems = gtsp_problems[:10]
gtsp_problems.sort(key=calculateLowerBoundSolutionCost)

# Optimize each instance
logging.info("Optimizing instances...")
all = []
for i in range(1):
    algorithm_results = optimize(gtsp_problems)
    Randomizer.setSeed(i+1 * 5000)
    all.append(algorithm_results)

plot_simple_instance_lines(all)


# Save solutions and results
logging.info("Logging results to Weights & Biases...")

group = config["group"]
log_table(group, config, *[(algo_name, algorithm_results[algo_name]) for algo_name in ALGO_MAP.keys()])

logging.info("Finished!")
