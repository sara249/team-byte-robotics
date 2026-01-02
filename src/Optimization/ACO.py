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

instance = GTSPInstance(
    filepath="data/testinstances/TestInstance.gtsp",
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
        [1, 2, 5],
        [0, 3, 4],
        #[5, 3]
    ]
)

def solve_aco(
    instance: GTSPInstance,
    c: float,
    cluster: int,
    number_of_ants: int,
    alpha: float = 1.0,
    beta: float = 2.0,
    rho: float = 0.5,
):
    
    n = instance.dimension
    num_clusters = instance.gtsp_sets
    time_max = cluster  # Interpretation: cluster = number of iterationens

    # 1. Initialize
    time_counter = 0

    tau: List[List[float]] = initialize_matrix(n, c)
    eta: List[List[float]] = initialize_eta_matrix(instance)
    node_to_cluster: List[int] = build_node_to_cluster(instance)

    best_tour = None
    best_cost = float("inf")

    while time_counter < time_max:
        time_counter += 1

        # 2. place ants
        visited_nodes_per_ant: List[List[int]] = [[] for _ in range(number_of_ants)]
        tabu_clusters_per_ant: List[List[int]] = [[] for _ in range(number_of_ants)]

        for k in range(number_of_ants):
            place_ant(k, instance, node_to_cluster, visited_nodes_per_ant, tabu_clusters_per_ant)

        # 3. construct solutions
        steps = num_clusters - 1

        for _ in range(steps):
            for k in range(number_of_ants):
                current_node = visited_nodes_per_ant[k][-1]
                tabu_clusters = set(tabu_clusters_per_ant[k])

                allowed_nodes: List[int] = []
                for node in range(n):
                    cluster_idx = node_to_cluster[node]
                    if cluster_idx not in tabu_clusters:
                        allowed_nodes.append(node)

                if not allowed_nodes:
                    continue

                # compute next node
                probabilities: List[float] = []
                for j in allowed_nodes:
                    p = compute_probability(
                        current_node,
                        j,
                        tau,
                        eta,
                        allowed_nodes,
                        alpha,
                        beta,
                    )
                    probabilities.append(p)

                r = random.random()
                cumulative = 0.0
                chosen = allowed_nodes[-1]
                for j, p in zip(allowed_nodes, probabilities):
                    cumulative += p
                    if r <= cumulative:
                        chosen = j
                        break

                # move ants
                visited_nodes_per_ant[k].append(chosen)
                tabu_clusters_per_ant[k].append(node_to_cluster[chosen])

        # 4. calculate tour cost and pheromone update
        delta_tau: List[List[float]] = initialize_matrix(n, 0.0)

        for k in range(number_of_ants):
            tour = visited_nodes_per_ant[k]

            if len(tour) < 2:
                continue

            cost = calculateSolutionCost(tour, instance)

            if cost < best_cost:
                best_cost = cost
                best_tour = tour[:]

            # Pheromones of ant: Q / L_k, hier Q = 1.0
            if cost > 0:
                deposit = 1.0 / cost
            else:
                deposit = 0.0

            # update pheromones on edges of the tour
            for idx in range(len(tour) - 1):
                i_node = tour[idx]
                j_node = tour[idx + 1]
                delta_tau[i_node][j_node] += deposit
                delta_tau[j_node][i_node] += deposit

            # cyclic tour: last to first
            last_node = tour[-1]
            first_node = tour[0]
            delta_tau[last_node][first_node] += deposit
            delta_tau[first_node][last_node] += deposit

        update_pheromones(tau, delta_tau, rho)

    return best_cost, best_tour

# ist fertig und richtig
def compute_probability(
    i: int,
    j: int,
    tau: List[List[float]],
    eta: List[List[float]],
    allowed_nodes: List[int],
    alpha: float,
    beta: float,
) -> float:
    denominator = 0.0
    for k in allowed_nodes:
        denominator += (tau[i][k] ** alpha) * (eta[i][k] ** beta)

    numerator = (tau[i][j] ** alpha) * (eta[i][j] ** beta)

    if denominator > 0.0:
        probability = numerator / denominator
    else:
        return 0.0

    return probability

# ist fertig und richtig, vielleicht unnötig
def visibilty(instance: GTSPInstance, i, j) -> float:
    if instance.edge_weights[i][j] <= 0:
        return 0
    d = 1 / instance.edge_weights[i][j]
    return d

def update_pheromones(
    tau: List[List[float]],
    delta_tau: List[List[float]],
    rho: float,
) -> None:
    """
    Globales Pheromonupdate:
    tau_ij = (1 - rho) * tau_ij + delta_tau_ij
    Modifiziert tau in-place.
    """
    n = len(tau)
    for i in range(n):
        for j in range(n):
            tau[i][j] = (1.0 - rho) * tau[i][j] + delta_tau[i][j]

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


if __name__ == "__main__":
    best_cost, best_tour = solve_aco(
        instance,
        c=1.0,
        cluster=10,
        number_of_ants=5,
        alpha=1.0,
        beta=2.0,
        rho=0.5,
    )

    print("Beste gefundene Tour:", best_tour)
    print("Kosten der besten Tour:", best_cost)