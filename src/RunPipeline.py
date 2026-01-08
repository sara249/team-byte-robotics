import logging
from pathlib import Path

from InputParsing.InstanceParser import readInstance
from Optimization.Optimization import optimize
from Plotting.InstanceVisualizer import plot_simple_instance_lines
from Plotting.LogWandb import log_table
from Util.ConfigLoader import load_config
from Util.Normalizer import calculateLowerBoundSolutionCost
from Util.Randomizer import Randomizer

from Util.AlgorithmMap import ALGO_MAP

def run_classical_baselines():
    # Load variables from config.yml
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    config = load_config()

    # Read all instances
    logging.info("Reading instances...")
    dataset_path = Path(__file__).parent.parent / "Dataset/RandomSampled" #Path(config["dataset_path"]) 
    gtsp_problems = [readInstance(path) for path in dataset_path.rglob("*.tmp") if readInstance(path) is not None]
    gtsp_problems.sort(key=calculateLowerBoundSolutionCost)

    # Optimize each instance
    logging.info("Optimizing instances...")
    all = []
    for i in range(1):
        algorithm_results = optimize(gtsp_problems)
        logging.info("Applying seed...")
        Randomizer.setSeed(i+1 * 5000)
        all.append(algorithm_results)

    plot_simple_instance_lines(all)


    # Save solutions and results
    logging.info("Logging results to Weights & Biases...")

    group = config["group"]
    log_table(group, config, *[(algo_name, algorithm_results[algo_name]) for algo_name in ALGO_MAP.keys()])

    logging.info("Finished!")

    return all
