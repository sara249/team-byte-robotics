import copy
import logging
from typing import List, Tuple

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
            return generateRandomSolution(instance)
    return solution

def randomSearch(instance: GTSPInstance, config, wandb_run) -> Tuple[int, List]:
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
        
        log_data_step(wandb_run, "Random Search", instance, i, best_cost/lowerBound)

        if i % max(1, config["iteration_limit"] // 10) == 0:
            logging.debug(f"[RandomSearch] iter={i} best_cost={best_cost}")

    if best_solution is None:
        best_solution = generateRandomSolution(instance)
        best_cost = calculateSolutionCost(best_solution, instance)
    
    log_best_solution(wandb_run, "Random Search", lowerBound, int(best_cost)/lowerBound)
    return int(best_cost), best_solution


def multiShotRandom(instance: GTSPInstance, num_shots: int) -> Tuple[int, List[int], float]:
    """Run num_shots random solutions; return (best_cost, best_tour, avg_cost)."""
    best_tour = None
    best_cost = float("inf")
    total_cost = 0.0

    for _ in range(num_shots):
        candidate = generateRandomSolution(instance)
        cost = calculateSolutionCost(candidate, instance)
        total_cost += cost
        if cost < best_cost:
            best_cost = cost
            best_tour = candidate

    avg_cost = total_cost / num_shots
    return int(best_cost), best_tour, avg_cost


def OneShotRandom(instance: GTSPInstance, config=None, wandb_run=None) -> Tuple[int, List[int]]:
    """does not search, just generates a random solution and returns its cost"""
    solution = generateRandomSolution(instance)
    cost = calculateSolutionCost(solution, instance)
    lowerBound = calculateLowerBoundSolutionCost(instance)
    if (wandb_run) and ( config):
        log_data_step(wandb_run, "Stochastic Local Search", instance, 1, cost/lowerBound,)
        for i in range(int(config["iteration_limit"])):
            log_best_solution(wandb_run, "Random Search", instance.dimension, cost/lowerBound)

    return cost, solution