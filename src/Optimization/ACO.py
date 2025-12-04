from Util.Dataclasses import GTSPInstance, calculateSolutionCost
from typing import List


"""
eta = the visibility of node j from city i
alpha = the parameter to regulate the influence of tau_ij
beta = the parameter to reg- ulate the influence of eta_ij
tau = intensity of pheromones between nodes 
allowed_nodes = the set of nodes that have not been visited yet
c = konstant to initalize pheromone matrix
l = ants
cluster
"""

#TODO: allowed_nodes, pheromonupdate function, place_ant()

#TODO
def solve_aco(instance: GTSPInstance, c, cluster, number_of_ants):
    # 1. Initialize 
    time_counter = 0
    allowed_nodes = []
    visited_nodes: List[int] = []
    tau: List[List[float]] = initialize_matrix(instance.dimension, c)
    delta_tau: List[List[float]] = initialize_matrix(instance.dimension, 0)
    step_counter = 0

    # 2. place ants
    # TODO es muss für jede ameise einzeln angesetzt werden
    for k in number_of_ants:
            visited_node = place_ants()
            visited_nodes.append(visited_node)
            # place visited node in tabud

    # 3. choose next city
    # TODO: choose the next city to be visited according to the probability pijk given by Eq. (1). Move the ant k to the selected city. Insert the selected city in visitedk. Insert the group of selected city in tabuk.
    while step_counter <= cluster:
        step_counter += 1
    #TODO for each node
    if j in allowed_nodes:
        probability = compute_probability(i, j, alpha, beta, tau, eta, allowed_nodes)
    else:
        return 0

    return cost, tour

# ist fertig und richtig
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

# ist fertig und richtig
def visibilty(instance: GTSPInstance, i, j) -> float:
    if instance.edge_weights[i][j] <= 0:
        return 0
    d = 1 / instance.edge_weights[i][j]
    return d

#TODO
def update_pheromones(step_counter, tau):
    updated_tau = 
    return updated_tau

# ist fertig und richtig aber vielleicht unnötig
def initialize_matrix(dimension: int, value: float) -> List[List[float]]:
    matrix: List[List[float]] = []
    for _ in range(dimension):
        row = []
        for _ in range(dimension):
            row.append(value)
        matrix.append(row)
    return matrix

#TODO
def place_ants():
    return visited_node