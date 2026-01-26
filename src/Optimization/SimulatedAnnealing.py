import copy
import math
from typing import List

#from Constants import ITERATION_LIMIT, INITIAL_TEMPERATURE
from Plotting.LogWandb import log_data_step, log_best_solution
from Util.Dataclasses import GTSPInstance, calculateSolutionCost
from Util.Normalizer import calculateLowerBoundSolutionCost
from Util.Randomizer import Randomizer
from InputParsing.InstanceParser import readInstance
from Optimization.LocalSearch import stochasticLocalSearch

def neighbour_replace_within_cluster(solution: List, instance: GTSPInstance) -> List:
    """
    Replaces one node with another node from the same cluster.
    Keeps the start node fixed.
    """
    node_to_replace = Randomizer.choice(solution[1:])
    neighbor = solution[:]
    idx = neighbor.index(node_to_replace)

    for cluster in instance.gtsp_set_section:
        if node_to_replace in cluster:
            neighbor[idx] = Randomizer.choice(cluster)
            break

    return neighbor

def neighbour_swap_nodes(solution: List, instance: GTSPInstance) -> List:
    """
    Swaps two non-first nodes to locally change the tour structure.
    """
    neighbor = solution[:]
    i = Randomizer.randInt(1, len(solution)-1)
    j = Randomizer.randInt(1, len(solution)-1)
    neighbor[i], neighbor[j] = neighbor[j], neighbor[i]
    return neighbor

def neighbour_random_reinsert(solution: List, instance: GTSPInstance) -> List:
    """
    Removes a random node (except start) and reinserts it at a different position.
    """
    neighbor = solution[:]
    idx = Randomizer.randInt(1, len(solution)-1)
    node = neighbor.pop(idx)

    new_pos = Randomizer.randInt(1, len(solution)-1)
    neighbor.insert(new_pos, node)
    return neighbor

def pick_neighbor(solution, instance, T, T0):
    ratio = T / T0

    if ratio > 0.5:
        # High temperature: large structural moves
        r = Randomizer.rand()
        if r < 0.6:
            return neighbour_random_reinsert(solution, instance)
        else:
            return neighbour_swap_nodes(solution, instance)

    elif ratio > 0.1:
        # Medium temperature: mix
        r = Randomizer.rand()
        if r < 0.5:
            return neighbour_replace_within_cluster(solution, instance)
        elif r < 0.75:
            return neighbour_swap_nodes(solution, instance)
        else:
            return neighbour_random_reinsert(solution, instance)

    else:
        # Low temperature: fine tuning only
        return neighbour_replace_within_cluster(solution, instance)


def simulatedAnnealing(instance: GTSPInstance, config, wandb_run = None) -> tuple[int, list]:
    # Initial solution: pick one node from each cluster and shuffle
    solution = [Randomizer.choice(cluster) for cluster in instance.gtsp_set_section]
    Randomizer.shuffle(solution)

    # Fix the start node (solution must always start and end here)
    start_node = solution[0]

    cost = calculateSolutionCost(solution, instance)
    lowerBound = calculateLowerBoundSolutionCost(instance)

    # Initialize best cost and best solution
    best_cost = cost
    best_solution = solution.copy()

    T0 = config["simulated_annealing"]["initial_temperature"]
    iteration_limit = config["iteration_limit"]

    all_costs = []

    for i in range(1, iteration_limit + 1):
        # Logarithmic cooling schedule
        T = max(T0 / math.log(1 + i), 1e-6)

        # Generate neighbor while respecting fixed start node
        neighbor = pick_neighbor(solution, instance, T, T0)
        neighbor[0] = start_node

        neighbor_cost = calculateSolutionCost(neighbor, instance)

        # Metropolis criterion
        delta = neighbor_cost - cost
        if delta < 0 or Randomizer.rand() < math.exp(-delta / T):
            solution = neighbor
            cost = neighbor_cost

        # Update best solution if current is better
        if cost < best_cost:
            best_cost = cost
            best_solution = solution.copy()

        #log_data_step(wandb_run, "Simulated Annealing", instance, i, best_cost / lowerBound, T)
        all_costs.append((best_cost / lowerBound, i))

    #log_best_solution(wandb_run, "Simulated Annealing", instance.dimension, best_cost / lowerBound)

    return best_solution, best_cost

def simulatedAnnealing_simple(
    instance: GTSPInstance,
    config,
    wandb,
    iteration_limit: int = 1000,
    initial_temperature: float = 200,
):
    # Initial solution: pick one node from each cluster and shuffle
    solution = [Randomizer.choice(cluster) for cluster in instance.gtsp_set_section]
    Randomizer.shuffle(solution)

    # Fix the start node
    start_node = solution[0]

    cost = calculateSolutionCost(solution, instance)

    best_cost = cost
    best_solution = solution.copy()

    T0 = initial_temperature

    for i in range(1, iteration_limit + 1):
        # Logarithmic cooling schedule
        T = max(T0 / math.log(1 + i), 1e-6)

        # Generate neighbor while respecting fixed start node
        neighbor = pick_neighbor(solution, instance, T, T0)
        neighbor[0] = start_node

        neighbor_cost = calculateSolutionCost(neighbor, instance)

        # Metropolis criterion
        delta = neighbor_cost - cost
        if delta < 0 or Randomizer.rand() < math.exp(-delta / T):
            solution = neighbor
            cost = neighbor_cost

        # Update best solution
        if cost < best_cost:
            best_cost = cost
            best_solution = solution.copy()

    return best_solution, best_cost