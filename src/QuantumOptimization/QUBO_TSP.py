import itertools
import dimod
import neal 

import itertools

import numpy as np


def build_tsp_qubo_alternative(D, lam):
    """
    QUBO for TSP with variables x_{i,j}:
      x_{i,j} = 1 if city i is visited at position j

    Objective:
      Minimize tour length + penalties

    Constraints:
      - Each city appears exactly once
      - Each position is occupied by exactly one city
    """
    N = len(D)

    # same style as GTSP: dense matrix
    QUBO = np.zeros((N * N, N * N), dtype=float)

    def idx(city, position):
        # row-major flattening: (position block) then city
        # consistent with GTSP's idx(step, node) = step*N + node
        return position * N + city

    # --------------------------------------------------
    # Cost term: tour length
    # --------------------------------------------------
    for j in range(N):
        jp = (j + 1) % N
        for u in range(N):
            for w in range(N):
                if u != w:
                    QUBO[idx(u, j), idx(w, jp)] += D[u][w]

    # --------------------------------------------------
    # Constraint 1: each city exactly once
    #   sum_j x_{i,j} = 1
    # --------------------------------------------------
    for i in range(N):
        # linear terms
        for j in range(N):
            QUBO[idx(i, j), idx(i, j)] += -lam

        # quadratic terms
        for j, k in itertools.combinations(range(N), 2):
            a = idx(i, j)
            b = idx(i, k)
            QUBO[min(a, b), max(a, b)] += 2 * lam

    # --------------------------------------------------
    # Constraint 2: each position exactly once
    #   sum_i x_{i,j} = 1
    # --------------------------------------------------
    for j in range(N):
        # linear terms
        for i in range(N):
            QUBO[idx(i, j), idx(i, j)] += -lam

        # quadratic terms
        for i, k in itertools.combinations(range(N), 2):
            a = idx(i, j)
            b = idx(k, j)
            QUBO[min(a, b), max(a, b)] += 2 * lam

    return QUBO



import itertools

def build_tsp_qubo(D, lam):
    """
    Same encoding as build_tsp_qubo_alternative():
      - cost terms for transitions (including wrap-around)
      - constraints via (sum - 1)^2 expansion
        * linear: -lam
        * quadratic: +2*lam using combinations (unordered pairs)
    """
    N = len(D)
    Q = {}

    def v(i, j):
        return f"x_{i}_{j}"

    def add(a, b, val):
        Q[(a, b)] = Q.get((a, b), 0.0) + float(val)

    # -----------------------------
    # Cost term: tour length
    # -----------------------------
    for j in range(N):
        jp = (j + 1) % N
        for u in range(N):
            for w in range(N):
                if u == w:
                    continue
                add(v(u, j), v(w, jp), D[u][w])

    # -----------------------------
    # Constraint 1: each city exactly once
    #   sum_j x_{i,j} = 1
    # -----------------------------
    for i in range(N):
        # linear: -lam * x_{i,j}
        for j in range(N):
            add(v(i, j), v(i, j), -lam)

        # quadratic: +2*lam * x_{i,j} x_{i,k} for j<k
        for j, k in itertools.combinations(range(N), 2):
            add(v(i, j), v(i, k), 2 * lam)

    # -----------------------------
    # Constraint 2: each position exactly once
    #   sum_i x_{i,j} = 1
    # -----------------------------
    for j in range(N):
        # linear: -lam * x_{i,j}
        for i in range(N):
            add(v(i, j), v(i, j), -lam)

        # quadratic: +2*lam * x_{i,j} x_{k,j} for i<k
        for i, k in itertools.combinations(range(N), 2):
            add(v(i, j), v(k, j), 2 * lam)

    return Q








####### Test Instances
# Best Cost: 21
# D = [
#     [0, 2, 9, 10],
#     [1, 0, 6, 4],
#     [15, 7, 0, 8],
#     [6, 3, 12, 0]
# ]


# Best Cost: 154
D = [
    [0,  10, 15, 20, 18, 30, 25, 22, 27, 35, 40, 33],
    [10, 0,  12, 18, 16, 28, 23, 20, 25, 32, 38, 30],
    [15, 12, 0,  14, 10, 24, 20, 18, 22, 30, 36, 28],
    [20, 18, 14, 0,  12, 22, 18, 16, 20, 28, 34, 26],
    [18, 16, 10, 12, 0,  20, 16, 14, 18, 26, 32, 24],
    [30, 28, 24, 22, 20, 0,  10, 12, 14, 18, 24, 20],
    [25, 23, 20, 18, 16, 10, 0,  8,  12, 16, 22, 18],
    [22, 20, 18, 16, 14, 12, 8,  0,  10, 14, 20, 16],
    [27, 25, 22, 20, 18, 14, 12, 10, 0,  12, 18, 14],
    [35, 32, 30, 28, 26, 18, 16, 14, 12, 0,  10, 12],
    [40, 38, 36, 34, 32, 24, 22, 20, 18, 10, 0,  8 ],
    [33, 30, 28, 26, 24, 20, 18, 16, 14, 12, 8,  0 ],
]

#### Brute Force for testing smaller instances
def brute_force_tsp(D, start=0):   
    n = len(D)
    cities = list(range(n))
    best_tour = None
    best_cost = float("inf")
    for perm in itertools.permutations([c for c in cities if c != start]):
        tour = [start] + list(perm)
        cost = 0
        for i in range(n - 1):
            cost += D[tour[i]][tour[i + 1]]
        cost += D[tour[-1]][tour[0]]  
        if cost < best_cost:
            best_cost = cost
            best_tour = tour

    return best_tour, best_cost

###### comment in for Brute Force 
# if __name__ == "__main__":     
#     tour_ex, cost_ex = brute_force_tsp(D, start=0)
#     print("Brute Force: ")
#     print("Beste Tour (Bruteforce):", tour_ex)
#     print("Kosten (Bruteforce):", cost_ex)



if __name__=="__main__":
    lam = 100

    Q = build_tsp_qubo(D, lam)

    bqm = dimod.BinaryQuadraticModel.from_qubo(Q)

    sampler = neal.SimulatedAnnealingSampler()
    sampleset_sa = sampler.sample(bqm, num_reads=1000)
    best_sa = sampleset_sa.first
    tour_sa, cost_sa = decode_tour(best_sa.sample, D)
    print("Simulated Annealing: ")
    print("Tour (Reihenfolge der Städte):", tour_sa)
    print("Kosten (inkl. Rückweg):", cost_sa)
    print("Energy aus QUBO:", best_sa.energy)



