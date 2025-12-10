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
        [1, 2],
        [0, 4],
        [5, 3]
    ]
)

def zero_cost_matrix(instance: GTSPInstance):
    matrix = deepcopy(instance.edge_weights)
    print(matrix)
    return matrix

"""def swap_edges_to_pred(instance: GTSPInstance):
    return matrix

def transform_instance(instance: GTSPInstance):
    return transformed_matrix"""

zero_cost_matrix(instance)