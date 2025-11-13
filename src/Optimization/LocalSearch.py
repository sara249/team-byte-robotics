import copy
import logging
from typing import List

from src.Constants import ITERATION_LIMIT
from src.Util.Dataclasses import GTSPInstance, calculateSolutionCost
from src.Util.Randomizer import Randomizer


def generateNeighbor(solution: List, instance:GTSPInstance) -> List:
    node = Randomizer.choice(solution)

    neighbor = copy.deepcopy(solution)
    neighbor.remove(node)
    for cluster in instance.gtsp_set_section:
        if node in cluster:
            neighbor.insert(Randomizer.randInt(0, len(neighbor)), Randomizer.choice(cluster))

    return neighbor



def stochasticLocalSearch(instance: GTSPInstance) -> tuple[int, list]:
    # Initialise the solver
    solution =  Randomizer.shuffle([Randomizer.choice(cluster) for cluster in instance.gtsp_set_section])
    cost = calculateSolutionCost(solution, instance)
    # iteratively compare and generate other solution
    for i in range(ITERATION_LIMIT):
        neighbor = generateNeighbor(solution, instance)
        neighbor_cost = calculateSolutionCost(neighbor, instance)
        if neighbor_cost <= cost:
            solution = neighbor
            cost = neighbor_cost

    # Return the solutions cost and the solution
    logging.critical(cost)
    return cost, solution

