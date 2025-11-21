import logging
from typing import List, Tuple

#from Constants import ITERATION_LIMIT
from Util.Dataclasses import GTSPInstance, calculateSolutionCost
from Util.Randomizer import Randomizer



def generateRandomSolution(instance: GTSPInstance) -> List:
    """
    Wählt genau einen Knoten pro Cluster und permutiert die Reihenfolge zufällig.
    """
    solution = [Randomizer.choice(cluster) for cluster in instance.gtsp_set_section]
    solution = Randomizer.shuffle(solution)
    return solution

def randomSearch(instance: GTSPInstance, config) -> Tuple[int, List]:
    """
    Classical Random Search:
      - Ziehe ITERATION_LIMIT mal eine zufällige GTSP-Feasible-Lösung
      - Behalte die beste (minimale Kosten)
    Rückgabe: (cost, solution)
    """
    best_solution = None
    best_cost = float("inf")

    for i in range(config["iteration_limit"]):
        candidate = generateRandomSolution(instance)
        candidate_cost = calculateSolutionCost(candidate, instance)

        if candidate_cost < best_cost:
            best_cost = candidate_cost
            best_solution = candidate

        if i % max(1, config["iteration_limit"] // 10) == 0:
            logging.debug(f"[RandomSearch] iter={i} best_cost={best_cost}")

    if best_solution is None:
        best_solution = generateRandomSolution(instance)
        best_cost = calculateSolutionCost(best_solution, instance)

    
    #print(best_cost, best_solution)  # sanity check
    return int(best_cost), best_solution


def OneShotRandom(instance: GTSPInstance, config) -> Tuple[int, List[int]]:
    """does not search, just generates a random solution and returns its cost"""
    solution = generateRandomSolution(instance)
    cost = calculateSolutionCost(solution, instance)
    #print(cost, solution)  # sanity check
    return cost, solution
