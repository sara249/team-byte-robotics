from itertools import permutations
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
        [0, 3, 4],
        #[5, 3]
    ]
)

def brute_force_tsp(instance: GTSPInstance):
    dimension = instance.dimension
    nodes = range(dimension)
    cost_matrix = deepcopy(instance.edge_weights)

    best_cost = INF
    best_tour = None

    for perm in permutations(nodes[1:]):
        tour = (0,) + perm
        cost = 0
        valid = True

        for i in range(dimension-1):
            u = tour[i]
            v = tour[i+1]
            c = cost_matrix[u][v]

            if c >= INF:
                valid = False
                break
            cost += c

        if valid:
            c_back = cost_matrix[tour[-1]][tour[0]]
            if c_back >= INF:
                valid = False
            else:
                cost += c_back

        if valid and cost < best_cost:
            best_cost = cost
            best_tour = tour

    return best_cost, best_tour

if __name__ == "__main__":
    solution = brute_force_tsp(instance)
    print(solution)