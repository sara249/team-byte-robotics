from Util.Dataclasses import GTSPInstance, calculateSolutionCost
from typing import List
import random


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
    delta_tau: List[List[float]] = initialize_matrix(instance.dimension, 0.0)
    step_counter = 0

    node_to_group: List[int] = build_node_to_group(instance)

    # 2. place ants
    # visited_nodes_per_ant[k] = Liste der besuchten Knoten von Ameise k
    visited_nodes_per_ant: List[List[int]] = []
    # tabu_groups_per_ant[k] = Liste der bereits besuchten Gruppen von Ameise k
    tabu_groups_per_ant: List[List[int]] = []

    # Für jede Ameise eine eigene leere Liste anlegen
    for _ in range(number_of_ants):
        visited_nodes_per_ant.append([])   # noch keine Knoten besucht
        tabu_groups_per_ant.append([])     # noch keine Gruppen tabu

    for k in range(number_of_ants):
        place_ant(k, instance, visited_nodes_per_ant[k], tabu_groups_per_ant[k]) # place_ant() git besuchten knoten zurück
        # sollte place ant die tabu auch setzten oder lieber hier?


    # 3. Ameisen platzieren (Schritt 2 im Paper)
    for k in range(number_of_ants):
        place_ant(k,instance, node_to_group, visited_nodes_per_ant, tabu_groups_per_ant)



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

def place_ant(
    k: int,
    instance: GTSPInstance,
    node_to_group: List[int],
    visited_nodes_per_ant: List[List[int]],
    tabu_groups_per_ant: List[List[int]],
) -> None:
    """
    Platziert Ameise k auf einem zufälligen Startknoten:
    - trägt den Startknoten in visited_nodes_per_ant[k] ein
    - trägt die zugehörige Gruppe in tabu_groups_per_ant[k] ein
    """
    # zufälligen Startknoten wählen
    start_node = random.randrange(instance.dimension)

    # Knoten in die Tour dieser Ameise eintragen
    visited_nodes_per_ant[k].append(start_node)

    # Gruppe zu diesem Knoten bestimmen
    start_group = node_to_group[start_node]

    # Gruppe in die Tabu-Liste dieser Ameise eintragen
    tabu_groups_per_ant[k].append(start_group)


from typing import List
from Util.Dataclasses import GTSPInstance

def build_node_to_group(instance: GTSPInstance) -> List[int]:
    """
    Liefert für jeden Knoten (Index 0..dimension-1) die Gruppen-ID (Cluster-Index).
    node_to_group[v] = g  bedeutet: Knoten v gehört zu Cluster g.
    """
    node_to_group: List[int] = [-1] * instance.dimension

    for group_index, cluster in enumerate(instance.gtsp_set_section):
        for node in cluster:
            node_to_group[node] = group_index

    return node_to_group
