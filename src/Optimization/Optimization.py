import copy
import logging
import os
from pathlib import Path

from src.Constants import DATASET_PATH
from src.Optimization.LocalSearch import stochasticLocalSearch
from src.Util.Dataclasses import GTSPInstance


def optimize(instance: GTSPInstance) -> GTSPInstance:
    new_instance = copy.deepcopy(instance)
    logging.info("Stochastic Local Search on instance " + instance.name)
    cost, solution = stochasticLocalSearch(new_instance)
    logging.info("Finished Stochastic Local Search on instance " + instance.name)

    return new_instance
