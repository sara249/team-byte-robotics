import copy
import logging
import os
from pathlib import Path

from  Constants import DATASET_PATH
from  Optimization.LocalSearch import stochasticLocalSearch
from  Util.Dataclasses import GTSPInstance
from  Optimization.GLNS import gLargeNeighborhoodSearch


def optimize(instance: GTSPInstance):
    new_instance = copy.deepcopy(instance)
    logging.info("Stochastic Local Search on instance " + instance.name)
    cost, solution = stochasticLocalSearch(new_instance)
    logging.info("Finished Stochastic Local Search on instance " + instance.name)
    logging.info("GLNS "+ str(gLargeNeighborhoodSearch(instance.filepath)))

    return cost, solution
