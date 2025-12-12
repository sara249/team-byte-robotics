import itertools
import dimod
import neal 

def build_tsp_qubo(D, lam):
    """
    Builds a QUBO-Dict based on the formula:
        f(x) = Σ_{i,j} d_ij x_ij + λ[ (Σ_i (1 − Σ_j x_ij))² + (Σ_j (1 − Σ_i x_ij))² ]     
    Input:
      D   = Distance matrix
      lam = Penalty λ
    Return:
      QUBO-Dict Q
    """
    N = len(D)
    Q = {}

    def v(i, j):
        return f"x_{i}_{j}"

    # Costs: Transition j -> j+1
    for j in range(N - 1):
        for u in range(N):
            for w in range(N):          
                if u == w:
                    continue
                Q[(v(u, j), v(w, j+1))] = Q.get((v(u, j), v(w, j+1)), 0.0) + D[u][w]

    # Transition from last to start
    j = N - 1
    for u in range(N):
        for w in range(N):             
            if u == w:
                continue
            Q[(v(u, j), v(w, 0))] = Q.get((v(u, j), v(w, 0)), 0.0) + D[u][w]


    # side condition 1: each city only once
    for i in range(N):
        for j in range(N):
            Q[(v(i, j), v(i, j))] = Q.get((v(i, j), v(i, j)), 0) - 2 * lam

        for j, k in itertools.permutations(range(N), 2):
            Q[(v(i, j), v(i, k))] = Q.get((v(i, j), v(i, k)), 0) + lam

    # side condition 2: each position only once
    for j in range(N):
        # linear: -2λ x_ij
        for i in range(N):
            Q[(v(i, j), v(i, j))] = Q.get((v(i, j), v(i, j)), 0) - 2 * lam

        for i, k in itertools.permutations(range(N), 2):
            Q[(v(i, j), v(k, j))] = Q.get((v(i, j), v(k, j)), 0) + lam

    return Q

##### makes the return values more readable for debugging
def decode_tour(sample, D):   
    """
    sample: dict like {'x_0_0':1, 'x_0_1':0, ...}
    D: distance matrix
    Return: (tour_liste, costs)
    """
    N = len(D)
    pos_to_city = [None] * N

    for name, val in sample.items():
        if not name.startswith("x_") or val == 0:
            continue
        _, i, j = name.split("_")
        i, j = int(i), int(j)
        pos_to_city[j] = i

    tour = pos_to_city
    cost = 0.0
    for k in range(N - 1):
        cost += D[tour[k]][tour[k + 1]]
    cost += D[tour[-1]][tour[0]]  

    return tour, cost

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



