import copy
import heapq
import logging
import os
from pathlib import Path

from Constants import DATASET_PATH
from Optimization.LocalSearch import stochasticLocalSearch
from Optimization.SimulatedAnnealing import simulatedAnnealing
#from  Optimization.GLNS import gLargeNeighborhoodSearch
from Util.Dataclasses import GTSPInstance
from Optimization.RandomSearch import randomSearch, OneShotRandom

#TODO Test
def optimize_new(instance: GTSPInstance):

    new_instance = copy.deepcopy(instance)
    lowerBound = calculateLowerBoundSolutionCost(instance)
    results = {}
    try:
        # --- Stochastic Local Search ---
        cost_sls, sol_sls = stochasticLocalSearch(copy.deepcopy(new_instance))
        results["Stochastic Local Search"] = (cost_sls, sol_sls, instance.dimension)

        # --- Simulated Annealing ---
        cost_sa, sol_sa = simulatedAnnealing(copy.deepcopy(new_instance))
        results["Simulated Annealing"] = (cost_sa, sol_sa, instance.dimension)

        #cost_glns, sol_glns = gLargeNeighborhoodSearch(new_instance.filepath)
        #results["GLNS"] = (cost_glns/lowerBound, sol_glns, instance.dimension)

        cost_ran, sol_ran = randomSearch(new_instance)
        results["Random Search"] = (cost_ran, sol_ran, instance.dimension)


        cost_rs, sol_rs = OneShotRandom(new_instance)
        results["Random Sampling"] = (cost_rs, sol_rs, instance.dimension)
    except(ZeroDivisionError):
        logging.error(instance.name)

    return results

def calculateLowerBoundSolutionCost(instance: GTSPInstance) -> int:
    interClusterEdges =[]
    for cluster in instance.gtsp_set_section:
        for node in cluster:
            for value in instance.edge_weights[node-1]:
                if value > 0:
                    interClusterEdges.append(value)

    return sum(list(heapq.nsmallest(instance.gtsp_sets - 1, interClusterEdges)))