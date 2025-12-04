from Util.Dataclasses import GTSPInstance, calculateSolutionCost
from typing import List


"""
eta = the visibility of node j from city i
alpha = the parameter to regulate the influence of tau_ij
beta = the parameter to reg- ulate the influence of eta_ij
tau = intensity of pheromones between nodes 
allowed_nodes = the set of nodes that have not been visited yet
c = konstant to initalize pheromone matrix
ants
cluster
"""

#TODO: allowed_nodes, tau inizialisieren, pheromonupdate function


def solve_aco(instance: GTSPInstance, c, cluster, number_of_ants):
    time_counter = 0
    allowed_nodes = []
    visited_nodes: List[int] = []
    tau: List[List[float]] = initialize_matrix(instance.dimension, c)
    delta_tau: List[List[float]] = initialize_matrix(instance.dimension, 0)
    step_counter = 0

    while step_counter <= cluster:
        step_counter += 1
        for k in number_of_ants:
            visited_node = place_ant()
            visited_nodes.append(visited_node)
            # place visited node in tabud



    if j in allowed_nodes:
        probability = compute_probability(i, j, alpha, beta, tau, eta, allowed_nodes)
    else:
        return 0

    return cost, tour


def compute_probability(i, j, alpha, beta, tau: List[List[float]], eta: List[List[float]], allowed_nodes: List[int]) -> float:
    denominator = 0
    for k in allowed_nodes:
        denominator += (tau[i][k]** alpha) * (eta[i][k] ** beta)
    numerator = (tau[i][j]** alpha) * (eta[i][j] ** beta)
    if denominator > 0:
        probability = numerator / denominator
    else: 
        return 0
    return probability

def visibilty(instance: GTSPInstance, i, j) -> float:
    if instance.edge_weights[i][j] <= 0:
        return 0
    d = 1 / instance.edge_weights[i][j]
    return d

def update_pheromones(step_counter, tau):
    updated_tau = asdf
    return updated_tau

def initialize_matrix(dimension: int, value: float) -> List[List[float]]:
    matrix: List[List[float]] = []
    for _ in range(dimension):
        row = []
        for _ in range(dimension):
            row.append(value)
        matrix.append(row)
    return matrix

def place_ant()
    return visited_node