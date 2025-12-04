from Util.Dataclasses import GTSPInstance, calculateSolutionCost
from typing import List



"""
eta = the visibility of city j from city i
alpha = the parameter to regulate the influence of tau_ij
beta = the parameter to reg- ulate the influence of eta_ij
tau = intensity of pheromones between nodes 
allowed_k = the set of cities that have not been visited yet
"""

def solve_aco(instance: GTSPInstance):
    time = 0
    for edge in GTSPInstance.edge_weights:
        tau[i][j] = 0     #scheinbar soll hier c initalisiert werden...was ist c
    step_counter = 0

    while step_counter > m:
        step_counter += 1

    #return missing


def compute_probability(i, j, alpha, beta, tau: List[List[float]], eta: List[List[float]]) -> float:
    numerator = (tau[i][j]** alpha) * (eta[i][j] ** beta)
    denominator = sum()
    probability = numerator / denominator
    return probability


def visibilty(instance: GTSPInstance, i, j) -> float:
    if instance.edge_weights[i][j] <= 0:
        return 0
    d = 1 / instance.edge_weights[i][j]
    return d

def update_pheromones(step_counter, tau):
    updated_tau = 
    return updated_tau
    