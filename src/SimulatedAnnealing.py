import copy
import math
from typing import List

from Constants import ITERATION_LIMIT, INITIAL_TEMPERATURE
from Util.Dataclasses import GTSPInstance, calculateSolutionCost
from Util.Randomizer import Randomizer
from InputParsing.InstanceParser import readInstance
from Optimization.LocalSearch import stochasticLocalSearch


def simulatedAnnealing(instance: GTSPInstance) -> tuple[int, list]:
    # Initial solution: one random node from each cluster, shuffled
    solution = Randomizer.shuffle([Randomizer.choice(cluster) for cluster in instance.gtsp_set_section])
    cost = calculateSolutionCost(solution, instance)

    # Initial temperature
    T0 = INITIAL_TEMPERATURE

    for i in range(1, ITERATION_LIMIT + 1):
        # Logarithmic cooling schedule: T = T0 / log(1 + i)
        # TODO Korrelation zwischen Iteration Anzahl und Temp. Bei iteration_anzahl == T0 dann schlechte performance
        T = T0 / math.log(1 + i)
        #T = T0 / math.exp(1+i)

        # Generate a completely random new solution
        neighbor = Randomizer.shuffle([Randomizer.choice(cluster) for cluster in instance.gtsp_set_section])
        neighbor_cost = calculateSolutionCost(neighbor, instance)

        # Metropolis criterion
        delta = neighbor_cost - cost
        if delta < 0 or Randomizer.rand() < math.exp(-delta / T):
            solution = neighbor
            cost = neighbor_cost

    return cost, solution

if __name__ == "__main__":
    instance = readInstance("Dataset/DemoInstanceFile.tmp")
    #Local Search for comparison
    cost_ls, solution_ls = stochasticLocalSearch(instance)
    cost_sa, solution_sa = simulatedAnnealing(instance)
    print("LS Solution:", solution_ls, "Cost:", cost_ls)
    print("SA Solution:", solution_sa, "Cost:", cost_sa)