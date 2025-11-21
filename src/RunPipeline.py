import logging
from pathlib import Path

from InputParsing.InstanceParser import readInstance
from Optimization.Optimization import optimize
from Plotting.PlotsWandb import log_table
from Util.ConfigLoader import load_config
from Util.Randomizer import Randomizer

from AlgorithmMap import ALGO_MAP

from Util.ConfigLoader import load_config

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


# Optimize each instance
logging.info("Optimizing instances...")

algorithm_results = optimize(gtsp_problems)

# Save solutions and results
logging.info("Saving solutions and results...")

# Plot results
logging.info("Creating comparison plots...")
#compareAlgorithmResults(*[(algo_name, algorithm_results[algo_name]) for algo_name in ALGO_MAP.keys()])
log_table(config, *[(algo_name, algorithm_results[algo_name]) for algo_name in ALGO_MAP.keys()])

logging.info("Finished!")
