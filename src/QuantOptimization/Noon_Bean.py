from Util.Dataclasses import GTSPInstance
from copy import deepcopy

INF = 10**9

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
        [0, 4, 3],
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
    dimension = instance.dimension
    matrix = deepcopy(instance.edge_weights)
    cluster = deepcopy(instance.gtsp_set_section)
    #INF ist ja schon definiert

    #TODO

    
    return matrix

"""def transform_instance(instance: GTSPInstance):
    return transformed_matrix"""

from typing import List

def print_matrix_like_instance(matrix: List[List[int]]) -> None:
    print("edge_weights=[")
    for row in matrix:
        print(f"    {row},")
    print("]")

if __name__ == "__main__":
    base = zero_cost_matrix(instance)
    print("Zero-cost-Matrix:")
    print_matrix_like_instance(base)
