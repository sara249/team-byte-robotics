import copy
import logging
import os
from pathlib import Path

from src.Constants import DATASET_PATH
from src.Optimization.LocalSearch import stochasticLocalSearch
from src.Util.Dataclasses import GTSPInstance
from src.Optimization.RandomSearch import randomSearch


"""def optimizeStochSearch(instance: GTSPInstance):
    new_instance = copy.deepcopy(instance)
    logging.info("Stochastic Local Search on instance " + instance.name)
    cost, solution = stochasticLocalSearch(new_instance)
    logging.info("Finished Stochastic Local Search on instance " + instance.name)

    return cost, solution
"""

def optimizeRandSearch(instance: GTSPInstance):
    new_instance = copy.deepcopy(instance)
    logging.info("Random Search on instance " + instance.name)
    cost, solution = randomSearch(new_instance)
    logging.info("Finished Random Search on instance " + instance.name)
    print(cost, solution) #sanity check
    return cost, solution


optimizeRandSearch(GTSPInstance.from_tsp_file(Path(os.path.join(DATASET_PATH, "GTSP", "example.gtsp"))))