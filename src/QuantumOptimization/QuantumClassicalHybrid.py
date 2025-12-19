import dimod
import neal
import numpy as np

from QuantumOptimization.QUBO_TSP_1 import build_tsp_qubo_alternative, decode_tour

INF = 10**9

def build_cluster_tsp_matrix(instance):
    D = instance.edge_weights
    clusters = instance.gtsp_set_section
    K = instance.gtsp_sets

    W = np.full((K, K), INF)

    for a in range(K):
        for b in range(K):
            if a == b:
                W[a][b] = 0
                continue

            best = INF
            for i in clusters[a]:
                for j in clusters[b]:
                    if D[i][j] > 0:
                        best = min(best, D[i][j])

            W[a][b] = best

    return W


def solve_gtsp_dp(cluster_order, instance):
    D = instance.edge_weights
    clusters = instance.gtsp_set_section
    K = len(cluster_order)

    dp = {}
    parent = {}

    first_cluster = cluster_order[0]

    for v in clusters[first_cluster]:
        dp[v] = 0

    for step in range(1, K):
        new_dp = {}
        new_parent = {}

        c_prev = cluster_order[step - 1]
        c_curr = cluster_order[step]

        for u in dp:
            for v in clusters[c_curr]:
                if D[u][v] == 0:
                    continue
                cost = dp[u] + D[u][v]
                if v not in new_dp or cost < new_dp[v]:
                    new_dp[v] = cost
                    new_parent[v] = u

        if not new_dp:
            raise ValueError("DP dead end")

        dp = new_dp
        parent[step] = new_parent

    # close the cycle
    best_end = None
    best_cost = INF

    for v in dp:
        for u0 in clusters[first_cluster]:
            if D[v][u0] == 0:
                continue
            cost = dp[v] + D[v][u0]
            if cost < best_cost:
                best_cost = cost
                best_end = v

    if best_end is None:
        raise ValueError("No valid cycle closure")

    # reconstruct
    tour = [best_end]
    for step in reversed(range(1, K)):
        best_end = parent[step][best_end]
        tour.append(best_end)

    tour.reverse()
    return tour, best_cost


