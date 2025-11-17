import copy
import logging
import os
from pathlib import Path

from Constants import DATASET_PATH
from Optimization.LocalSearch import stochasticLocalSearch
from SimulatedAnnealing import simulatedAnnealing
#from  Optimization.GLNS import gLargeNeighborhoodSearch
from Util.Dataclasses import GTSPInstance

#TODO Test
def optimize_new(instance: GTSPInstance):
    new_instance = copy.deepcopy(instance)

    results = {}

    # --- Stochastic Local Search ---
    cost_sls, sol_sls = stochasticLocalSearch(copy.deepcopy(new_instance))
    results["Stochastic Local Search"] = (cost_sls, sol_sls, instance.dimension)

    # --- Simulated Annealing ---
    cost_sa, sol_sa = simulatedAnnealing(copy.deepcopy(new_instance))
    results["Simulated Annealing"] = (cost_sa, sol_sa, instance.dimension)

    return results
