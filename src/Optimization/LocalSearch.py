import copy
import logging
from typing import List

#from  Constants import ITERATION_LIMIT
from Optimization.RandomSearch import generateRandomSolution
from Plotting.LogWandb import log_best_solution, log_data_step
from  Util.Dataclasses import GTSPInstance, calculateSolutionCost
from Util.Normalizer import calculateLowerBoundSolutionCost
from  Util.Randomizer import Randomizer

from typing import List

def generateNeighbor(solution: List, instance:GTSPInstance) -> List:
    node = Randomizer.choice(solution)

    neighbor = copy.deepcopy(solution)
    neighbor.remove(node)
    for cluster in instance.gtsp_set_section:
        if node in cluster:
            neighbor.insert(Randomizer.randInt(0, len(neighbor)), Randomizer.choice(cluster))

    # TODO: Random neighbour generierung mit null kanten abändern
    return neighbor



def stochasticLocalSearch(instance: GTSPInstance, config, run, t0) -> tuple[int, list]:
    # Initialise the solver
    solution =  generateRandomSolution(instance)
    cost = calculateSolutionCost(solution, instance)
    lowerBound = calculateLowerBoundSolutionCost(instance)
    best_cost = cost

    # iteratively compare and generate other solution
    for i in range(config["iteration_limit"]):
        neighbor = generateRandomSolution(instance)
        neighbor_cost = calculateSolutionCost(neighbor, instance)
        if neighbor_cost <= cost:
            solution = neighbor
            cost = neighbor_cost
        best_cost = min(best_cost, cost)
        log_data_step(run, "Stochastic Local Search", instance, i, best_cost/lowerBound, i)

    log_best_solution(run, "Stochastic Local Search", lowerBound, cost/lowerBound)
    # Return the solutions cost and the solution
    return cost, solution

