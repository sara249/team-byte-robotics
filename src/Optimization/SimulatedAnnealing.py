import copy
import math
from typing import List

from Constants import ITERATION_LIMIT, INITIAL_TEMPERATURE
from Optimization.RandomSearch import generateRandomSolution
from Util.Dataclasses import GTSPInstance, calculateSolutionCost
from Util.Randomizer import Randomizer
from InputParsing.InstanceParser import readInstance
from Optimization.LocalSearch import stochasticLocalSearch


def generateNeighbor(solution: List, instance:GTSPInstance) -> List:
    node = Randomizer.choice(solution)

    neighbor = copy.deepcopy(solution)
    neighbor.remove(node)
    for cluster in instance.gtsp_set_section:
        if node in cluster:
            neighbor.insert(Randomizer.randInt(0, len(neighbor)), Randomizer.choice(cluster))

    return neighbor


def simulatedAnnealing(instance: GTSPInstance) -> tuple[int, list]:
    # Initial solution: one random node from each cluster, shuffled
    solution = Randomizer.shuffle([Randomizer.choice(cluster) for cluster in instance.gtsp_set_section])
    cost = calculateSolutionCost(solution, instance)

    # Initial temperature
    T0 = INITIAL_TEMPERATURE

    for i in range(1, ITERATION_LIMIT + 1):
        # Logarithmic cooling schedule: T = T0 / log(1 + i)
        T = T0 / math.log(1 + i)

        # Generate a completely random new solution
        #TODO: Replace with neighbour not randomized
        neighbor = generateRandomSolution(instance)
        neighbor_cost = calculateSolutionCost(neighbor, instance)

        # Metropolis criterion
        delta = neighbor_cost - cost
        if delta < 0 or Randomizer.rand() < math.exp(-delta / T):
            solution = neighbor
            cost = neighbor_cost

    return cost, solution

