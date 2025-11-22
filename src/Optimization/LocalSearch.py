import copy
import logging
from typing import List

from  Constants import ITERATION_LIMIT
from Optimization.RandomSearch import generateRandomSolution
from Util.Dataclasses import GTSPInstance, calculateSolutionCost, validateSolution
from  Util.Randomizer import Randomizer

from typing import List

def generateNeighbor(solution: List, instance:GTSPInstance) -> List:
    # Pick a cluster

    # choose a random node
    node = Randomizer.choice(solution)

    neighbor = copy.deepcopy(solution)
    neighbor.remove(node)
    for cluster in instance.gtsp_set_section:
        if node in cluster:
            neighbor.insert(Randomizer.randInt(0, len(neighbor)), Randomizer.choice(cluster))

    # TODO: Random neighbour generierung mit null kanten abändern
    return neighbor



def stochasticLocalSearch(instance: GTSPInstance) -> tuple[int, list]:
    # Initialise the solver
    solution =  Randomizer.shuffle([Randomizer.choice(cluster) for cluster in instance.gtsp_set_section])
    cost = calculateSolutionCost(solution, instance)
    # iteratively compare and generate other solution
    for i in range(ITERATION_LIMIT):
        neighbor = generateRandomSolution(instance)
        validateSolution(neighbor, instance)
        neighbor_cost = calculateSolutionCost(neighbor, instance)
        if neighbor_cost <= cost:
            solution = neighbor
            cost = neighbor_cost

    # Return the solutions cost and the solution
    return cost, solution

