import copy
import logging
import os
from pathlib import Path

from Constants import DATASET_PATH
from Optimization.LocalSearch import stochasticLocalSearch
from Optimization.SimulatedAnnealing import simulatedAnnealing
from  Optimization.GLNS import gLargeNeighborhoodSearch
from Util.Dataclasses import GTSPInstance
from Optimization.RandomSearch import randomSearch, OneShotRandom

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

    cost_glns, sol_glns = gLargeNeighborhoodSearch(new_instance.filepath)
    results["GLNS"] = (cost_glns, sol_glns, instance.dimension)

    cost_ran, sol_ran = randomSearch(new_instance)
    results["Random Search"] = (cost_ran, sol_ran, instance.dimension)

    cost_rs, sol_rs = OneShotRandom(new_instance)
    results["Random Sampling"] = (cost_rs, sol_rs, instance.dimension)

    return results
