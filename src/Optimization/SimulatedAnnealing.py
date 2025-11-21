import copy
import math
from typing import List

#from Constants import ITERATION_LIMIT, INITIAL_TEMPERATURE
from Plotting.LogWandb import log_data_step
from Util.Dataclasses import GTSPInstance, calculateSolutionCost
from Util.Normalizer import calculateLowerBoundSolutionCost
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


def simulatedAnnealing(instance: GTSPInstance, config, run, t0) -> tuple[int, list]:
    # Initial solution: one random node from each cluster, shuffled
    solution = Randomizer.shuffle([Randomizer.choice(cluster) for cluster in instance.gtsp_set_section])
    cost = calculateSolutionCost(solution, instance)
    lowerBound = calculateLowerBoundSolutionCost(instance)
    best_cost = cost

    # Initial temperature
    T0 = config["simulated_annealing"]["initial_temperature"]
    iteration_limit = config["iteration_limit"]

    for i in range(1, iteration_limit + 1):
        # Logarithmic cooling schedule: T = T0 / log(1 + i)
        # TODO Korrelation zwischen Iteration Anzahl und Temp. Bei iteration_anzahl == T0 dann schlechte performance
        T = T0 / math.log(1 + i)
        #T = T0 / math.exp(1+i)

        # Generate a completely random new solution
        neighbor = generateNeighbor(solution, instance)
        neighbor_cost = calculateSolutionCost(neighbor, instance)

        # Metropolis criterion
        delta = neighbor_cost - cost
        if delta < 0 or Randomizer.rand() < math.exp(-delta / T):
            solution = neighbor
            cost = neighbor_cost
        best_cost = min(best_cost, cost)
        log_data_step(run, "Simulated Annealing", instance, i, best_cost/lowerBound, instance.dimension, t0, T)


    return cost, solution

