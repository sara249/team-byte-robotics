import logging
from typing import List, Tuple

from src.Constants import ITERATION_LIMIT
from src.Util.Dataclasses import GTSPInstance, calculateSolutionCost
from src.Util.Randomizer import Randomizer

instance = GTSPInstance(
    name="TestInstance",
    problem_type="GTSP",
    comment="Kleine Testinstanz",
    dimension=6,
    gtsp_sets=3,
    edge_weight_type="EXPLICIT",
    edge_weight_format="FULL_MATRIX",
    edge_weights=[
        [0, 10, 15, 20, 25, 30],
        [10, 0, 35, 25, 17, 28],
        [15, 35, 0, 30, 20, 22],
        [20, 25, 30, 0, 14, 19],
        [25, 17, 20, 14, 0, 16],
        [30, 28, 22, 19, 16, 0]
    ],
    gtsp_set_section=[
        [1, 2],
        [3, 4],
        [5, 6]
    ]
)


def generateRandomSolution(instance: GTSPInstance) -> List:
    """
    Wählt genau einen Knoten pro Cluster und permutiert die Reihenfolge zufällig.
    """
    solution = [Randomizer.choice(cluster) for cluster in instance.gtsp_set_section]
    solution = Randomizer.shuffle(solution)
    return solution

def randomSearch(instance: GTSPInstance) -> Tuple[int, List]:
    """
    Classical Random Search:
      - Ziehe ITERATION_LIMIT mal eine zufällige GTSP-Feasible-Lösung
      - Behalte die beste (minimale Kosten)
    Rückgabe: (cost, solution)
    """
    best_solution = None
    best_cost = float("inf")

    for i in range(ITERATION_LIMIT):
        candidate = generateRandomSolution(instance)
        candidate_cost = calculateSolutionCost(candidate, instance)

        if candidate_cost < best_cost:
            best_cost = candidate_cost
            best_solution = candidate

        if i % max(1, ITERATION_LIMIT // 10) == 0:
            logging.debug(f"[RandomSearch] iter={i} best_cost={best_cost}")

    if best_solution is None:
        best_solution = generateRandomSolution(instance)
        best_cost = calculateSolutionCost(best_solution, instance)

    
    print(best_cost, best_solution)  # sanity check
    return int(best_cost), best_solution


def OneShotRandom(instance: GTSPInstance) -> Tuple[int, List[int]]:
    """does not search, just generates a random solution and returns its cost"""
    solution = generateRandomSolution(instance)
    cost = calculateSolutionCost(solution, instance)
    print(cost, solution)  # sanity check
    return cost, solution


if __name__ == "__main__":
    for _ in range(50):
        #OneShotRandom(instance)
        randomSearch(instance)