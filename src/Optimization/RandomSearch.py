import copy
import logging
from typing import List, Tuple

#from Constants import ITERATION_LIMIT
from Plotting.LogWandb import log_best_solution, log_data_step
from Util.Dataclasses import GTSPInstance, calculateSolutionCost
from Util.Normalizer import calculateLowerBoundSolutionCost
from Util.Randomizer import Randomizer



def generateRandomSolution(instance: GTSPInstance) -> List:
    """
    Wählt genau einen Knoten pro Cluster und permutiert die Reihenfolge zufällig.
    """
    randomClusterTour = Randomizer.shuffle(instance.gtsp_set_section)
    solution = []
    node = Randomizer.choice(randomClusterTour[0])
    solution.append(node)
    for i in range(1,len(randomClusterTour)):
        prospects = Randomizer.shuffle(randomClusterTour[i])
        old = node
        for prospect in prospects:
            if instance.edge_weights[node][prospect] > 0:
                solution.append(prospect)
                node=prospect
                break
        if old == node:
            #TODO: CRITICAL, since no valid path from A to B has been found
            return generateRandomSolution(instance)
    #solution = [Randomizer.choice(cluster) for cluster in instance.gtsp_set_section]
    #solution = Randomizer.shuffle(solution)
    return solution

def randomSearch(instance: GTSPInstance, config, run, t0) -> Tuple[int, List]:
    """
    Classical Random Search:
      - Ziehe ITERATION_LIMIT mal eine zufällige GTSP-Feasible-Lösung
      - Behalte die beste (minimale Kosten)
    Rückgabe: (cost, solution)
    """
    best_solution = None
    best_cost = float("inf")
    lowerBound = calculateLowerBoundSolutionCost(instance)

    for i in range(config["iteration_limit"]):
        candidate = generateRandomSolution(instance)
        candidate_cost = calculateSolutionCost(candidate, instance)

        if candidate_cost < best_cost:
            best_cost = candidate_cost
            best_solution = candidate
        
        log_data_step(run, "Random Search", instance, i, best_cost/lowerBound)

        if i % max(1, config["iteration_limit"] // 10) == 0:
            logging.debug(f"[RandomSearch] iter={i} best_cost={best_cost}")

    if best_solution is None:
        best_solution = generateRandomSolution(instance)
        best_cost = calculateSolutionCost(best_solution, instance)
    
    log_best_solution(run, "Random Search", lowerBound, int(best_cost)/lowerBound)
    return int(best_cost), best_solution


def OneShotRandom(instance: GTSPInstance, config, run, t0) -> Tuple[int, List[int]]:
    """does not search, just generates a random solution and returns its cost"""
    solution = generateRandomSolution(instance)
    cost = calculateSolutionCost(solution, instance)
    lowerBound = calculateLowerBoundSolutionCost(instance)
    log_data_step(run, "Stochastic Local Search", instance, 1, cost/lowerBound,)
    for i in range(int(config["iteration_limit"])):
        log_best_solution(run, "Random Search", instance.dimension, cost/lowerBound)
    return cost, solution
