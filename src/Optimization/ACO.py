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

"""
Von ChatGPT, weil Paper keine antowrt liefert
 α groß, β klein → Ameisen folgen stark den Pheromonen, werden schnell „blind“ und explorieren wenig.
 α klein, β groß → Ameisen folgen stark der Distanzheuristik (1/d), verhalten sich fast wie ein gieriger Algorithmus.
"""

#TODO: allowed_nodes, pheromonupdate function

#TODO
def solve_aco(instance: GTSPInstance, c, cluster, number_of_ants):
    # 1. Initialize 
    time_counter = 0
    allowed_nodes = []
    visited_nodes: List[int] = []
    tau: List[List[float]] = initialize_matrix(instance.dimension, c)
    delta_tau: List[List[float]] = initialize_matrix(instance.dimension, 0.0)
    step_counter = 0

    eta = initialize_eta_matrix(instance)

    node_to_cluster: List[int] = build_node_to_cluster(instance)

    # 2. place ants
    visited_nodes_per_ant: List[List[int]] = []
    tabu_clusters_per_ant: List[List[int]] = []

    # Für jede Ameise eine eigene leere Liste anlegen
    for _ in range(number_of_ants):
        visited_nodes_per_ant.append([])
        tabu_clusters_per_ant.append([])

    for k in range(number_of_ants):
        place_ant(k, instance, node_to_cluster, visited_nodes_per_ant, tabu_clusters_per_ant)


    # 3. choose next node

    current_node = visited_nodes_per_ant[a][-1]

    # TODO: choose the next node to be visited according to the probability pijk given by Eq. (1). Move the ant k to the selected city. Insert the selected city in visitedk. Insert the cluster of selected city in tabuk.
    while step_counter <= cluster:
        step_counter += 1

    #TODO Calculate allowed nodes for every ant
    #TODO compute next city based on probability and place_ant()
    
    for ant in range(number_of_ants):



    #TODO for each node for each ant
        if j in allowed_nodes:
            probability = compute_probability(i, j, tau, eta, allowed_nodes, alpha=1, beta=1)
            pass
        else:
            return 0
    cost = 0
    tour = None 
    return cost, tour

# ist fertig und richtig
def compute_probability(i, j, tau: List[List[float]], eta: List[List[float]], allowed_nodes: List[int],  alpha, beta) -> float:
    denominator = 0
    for k in allowed_nodes:
        denominator += (tau[i][k]** alpha) * (eta[i][k] ** beta)
    numerator = (tau[i][j]** alpha) * (eta[i][j] ** beta)
    if denominator > 0:
        probability = numerator / denominator
    else: 
        return 0
    return probability

# ist fertig und richtig, vielleicht unnötig
def visibilty(instance: GTSPInstance, i, j) -> float:
    if instance.edge_weights[i][j] <= 0:
        return 0
    d = 1 / instance.edge_weights[i][j]
    return d

#TODO
def update_pheromones(step_counter, tau):
    updated_tau = 0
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

#fertig und richtig...glaube ich
def place_ant(
    k: int,
    instance: GTSPInstance,
    node_to_cluster: List[int],
    visited_nodes_per_ant: List[List[int]],
    tabu_clusters_per_ant: List[List[int]],
) -> None:
    """
    Platziert Ameise k auf einem zufälligen Startknoten:
    - trägt den Startknoten in visited_nodes_per_ant[k] ein
    - trägt die zugehörige Gruppe in tabu_clusters_per_ant[k] ein
    """
    # zufälligen Startknoten wählen
    start_node = random.randrange(instance.dimension)

    # Knoten in die Tour dieser Ameise eintragen
    visited_nodes_per_ant[k].append(start_node)

    # Gruppe zu diesem Knoten bestimmen
    start_cluster = node_to_cluster[start_node]

    # Gruppe in die Tabu-Liste dieser Ameise eintragen
    tabu_clusters_per_ant[k].append(start_cluster)

# kein Plan was hier abgeht
def build_node_to_cluster(instance: GTSPInstance) -> List[int]:
    """
    Liefert für jeden Knoten (Index 0..dimension-1) die Gruppen-ID (Cluster-Index).
    node_to_cluster[v] = g  bedeutet: Knoten v gehört zu Cluster g.
    """
    node_to_cluster: List[int] = [-1] * instance.dimension

    for cluster_index, cluster in enumerate(instance.gtsp_set_section):
        for node in cluster:
            node_to_cluster[node] = cluster_index

    return node_to_cluster

# ist fertig und richtig
def initialize_eta_matrix(instance) -> List[List[float]]:
    """
    Initialisiert die Sichtbarkeitsmatrix eta[][] basierend auf den Distanzen zwischen den Knoten.
    :param instance: Das GTSP-Problem-Instanzobjekt, das die Distanzmatrix enthält.
    :return: Die initialisierte Sichtbarkeitsmatrix eta[][].
    """
    dimension = instance.dimension
    distance_matrix = instance.edge_weights

    eta = [[0.0 for _ in range(dimension)] for _ in range(dimension)]

    for i in range(dimension):
        for j in range(dimension):
            if distance_matrix[i][j] > 0:
                eta[i][j] = visibilty(instance, i, j)      #1.0 / distance_matrix[i][j]
            else:
                eta[i][j] = 0.0

    return eta
