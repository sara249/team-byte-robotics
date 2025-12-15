from Util.Dataclasses import GTSPInstance
from copy import deepcopy
from typing import List


#TODO try out different INFs, Never mix 10^9 with annealing-based solvers.
INF = 10_000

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

def zero_cost_matrix(instance: GTSPInstance):
    matrix = deepcopy(instance.edge_weights)

    for cluster in instance.gtsp_set_section:
        if len(cluster) <= 1:
            continue
        else:
            for i in cluster:
                for j in cluster:
                    if i != j:
                        matrix[i][j] = INF

            k = len(cluster)
            for idx, u in enumerate(cluster):
                v = cluster[(idx + 1) % k]
                matrix[u][v] = 0
                
    print(matrix)
    return matrix

def swap_edges_to_pred(instance: GTSPInstance, base):
    n = instance.dimension
    C_orig = instance.edge_weights
    matrix = deepcopy(base)
    clusters = instance.gtsp_set_section

    cluster_of = [-1] * n
    for cid, cl in enumerate(clusters):
        for v in cl:
            cluster_of[v] = cid

    pred = [-1] * n
    for cl in clusters:
        k = len(cl)
        if k == 1:
            v = cl[0]
            pred[v] = v
            continue
        for i, v in enumerate(cl):
            pred[v] = cl[(i - 1) % k]

    for u in range(n):
        for w in range(n):
            if cluster_of[u] != cluster_of[w]:
                matrix[u][w] = INF

    for u in range(n):
        for w in range(n):
            if u == w:
                continue
            if cluster_of[u] == cluster_of[w]:
                continue

            cost = C_orig[u][w]
            if cost >= INF:
                continue

            p = pred[u]

            if cost < matrix[p][w]:
                matrix[p][w] = cost

    return matrix


def transform_instance(instance: GTSPInstance):
    base = zero_cost_matrix(instance)
    transformed_matrix = swap_edges_to_pred(instance, base)
    return transformed_matrix

def print_matrix_like_instance(matrix: List[List[int]]) -> None:
    print("edge_weights=[")
    for row in matrix:
        print(f"    {row},")
    print("]")

if __name__ == "__main__":
    base = zero_cost_matrix(instance)
    transformed = swap_edges_to_pred(instance, base)
    print_matrix_like_instance(transformed)