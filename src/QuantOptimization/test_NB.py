from itertools import permutations
from Util.Dataclasses import GTSPInstance
from copy import deepcopy

INF = 10**9


#Die Matrix ist in TSP instance von der Noon-Bean-Transformation
#TODO: kleine matrix als GTSP erstellen -> mit NoonBean in ATSP umwandeln -> ATSP dann hier reinkopieren und bruteforcen lassen
#TODO: vorherige GTSP matrix durch klassichen solver lösen lassen -> Kosten vergleichen

instance = GTSPInstance(
    filepath="data/testinstances/TestInstance.gtsp",
    name="ATSP Instance",
    problem_type="GTSP",
    comment="Kleine ATSPTestinstanz",
    dimension=6,
    gtsp_sets=0,
    edge_weight_type="EXPLICIT",
    edge_weight_format="FULL_MATRIX",
    edge_weights=[
        [0, 25, 30, 0, 1000000000, 19],
        [15, 0, 0, 30, 20, 1000000000],
        [30, 1000000000, 0, 19, 16, 0],
        [1000000000, 17, 20, 0, 0, 16],
        [0, 10, 15, 1000000000, 0, 30],
        [10, 0, 1000000000, 25, 17, 0],
    ],
    gtsp_set_section=[]
)


# Läuft aktuell noch nicht zurück zum Startknoten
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

        for i in range(dimension - 1):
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
            best_tour = tour + (tour[0],)

    return best_cost, best_tour

if __name__ == "__main__":
    solution = brute_force_tsp(instance)
    print(solution)