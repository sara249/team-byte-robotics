import copy
from Optimization.RandomSearch import generateRandomSolution
from Plotting.LogWandb import log_best_solution, log_data_step
from Util.Dataclasses import GTSPInstance, calculateSolutionCost, validateSolution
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

    return neighbor

def swapClusters(solution: List, instance:GTSPInstance):
    m = len(solution)
    i = Randomizer.randInt(0, m - 1)
    node = solution[i]
    prev_removed = solution[i - 1] if i > 0 else solution[-1]
    next_removed = solution[i + 1] if i < m - 1 else solution[0]
    if instance.edge_weights[prev_removed][next_removed] == 0:
        return solution[:]

    base = solution[:]
    base.pop(i)

    candidates = []
    base_len = len(base)
    for pos in range(base_len + 1):
        if pos == 0:
            prev_ins = base[-1]
            next_ins = base[0]
        elif pos == base_len:
            prev_ins = base[-1]
            next_ins = base[0]
        else:
            prev_ins = base[pos - 1]
            next_ins = base[pos]
        if prev_ins == prev_removed and next_ins == next_removed:
            continue

        if instance.edge_weights[prev_ins][node] == 0:
            continue
        if instance.edge_weights[node][next_ins] == 0:
            continue

        candidates.append(pos)
    if not candidates:
        return solution[:]

    pos = Randomizer.choice(candidates)
    neighbor = base[:]
    neighbor.insert(pos, node)

    return neighbor


def swapNodeInCluster(solution: List, instance: GTSPInstance):
    m = len(solution)
    i = Randomizer.randInt(0, m - 1)
    current_node = solution[i]
    chosen_cluster = None
    for cluster in instance.gtsp_set_section:
        if current_node in cluster:
            chosen_cluster = cluster
            break
    prev_node = solution[i - 1] if i > 0 else solution[-1]
    next_node = solution[i + 1] if i < m - 1 else solution[0]
    reachable_from_prev = {
        v for v in chosen_cluster
        if instance.edge_weights[prev_node][v] != 0 and v != i
    }
    reaching_next = {
        v for v in chosen_cluster
        if instance.edge_weights[v][next_node] != 0
    }
    candidates = list((reachable_from_prev & reaching_next) - {current_node})

    if not candidates:
        return solution[:]

    new_node = Randomizer.choice(candidates)

    neighbor = solution[:]
    neighbor[i] = new_node
    return neighbor

def stochasticLocalSearch(instance: GTSPInstance, config, wandb_run) -> tuple[int, list]:
    # Initialise the solver
    solution =  generateRandomSolution(instance)
    cost = calculateSolutionCost(solution, instance)
    lowerBound = calculateLowerBoundSolutionCost(instance)
    best_cost = cost
    mutationStrength = 1

    # iteratively compare and generate other solution
    for i in range(config["iteration_limit"]):
        #neighbor = generateRandomSolution(instance)
        if mutationStrength > instance.dimension:
            mutationStrength = instance.dimension
        if mutationStrength < 1:
            mutationStrength = 1

        for _ in range(int(mutationStrength)):
            if Randomizer.randInt(0, 1) == 0:
                neighbor =  swapNodeInCluster(solution, instance)
                validateSolution(neighbor, instance)
            else:
                neighbor = swapClusters(solution, instance)
                #print(instance.name)
                validateSolution(neighbor, instance)


        neighbor_cost = calculateSolutionCost(neighbor, instance)
        if neighbor_cost <= cost:
            solution = neighbor
            cost = neighbor_cost
            mutationStrength *= 2
        else:
            mutationStrength = mutationStrength/2
        best_cost = min(best_cost, cost)
        log_data_step(wandb_run, "Stochastic Local Search", instance, i, best_cost/lowerBound, i)

    log_best_solution(wandb_run, "Stochastic Local Search", instance.dimension, cost/lowerBound)
    # Return the solutions cost and the solution
    return cost, solution

def stochasticLocalSearch_simple(instance: GTSPInstance) -> tuple[int, list]:
    # Initialise the solver
    solution =  generateRandomSolution(instance)
    cost = calculateSolutionCost(solution, instance)
    lowerBound = calculateLowerBoundSolutionCost(instance)
    best_cost = cost
    mutationStrength = 1

    # iteratively compare and generate other solution
    for i in range(1000):
        #neighbor = generateRandomSolution(instance)
        if mutationStrength > instance.dimension:
            mutationStrength = instance.dimension
        if mutationStrength < 1:
            mutationStrength = 1

        for _ in range(int(mutationStrength)):
            if Randomizer.randInt(0, 1) == 0:
                neighbor =  swapNodeInCluster(solution, instance)
                validateSolution(neighbor, instance)
            else:
                neighbor = swapClusters(solution, instance)
                #print(instance.name)
                validateSolution(neighbor, instance)


        neighbor_cost = calculateSolutionCost(neighbor, instance)
        if neighbor_cost <= cost:
            solution = neighbor
            cost = neighbor_cost
            mutationStrength *= 2
        else:
            mutationStrength = mutationStrength/2
        best_cost = min(best_cost, cost)
    # Return the solutions cost and the solution
    return cost, solution
