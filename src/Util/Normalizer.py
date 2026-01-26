import heapq
import math 

from Util.Dataclasses import GTSPInstance


def cluster_edge_cost(instance, ci, cj):
    best = math.inf
    for u in instance.gtsp_set_section[ci]:
        for v in instance.gtsp_set_section[cj]:
            cost = instance.edge_weights[u][v]
            if cost > 0 and cost < best:
                best = cost
    return best

def calculateLowerBoundSolutionCost(instance: GTSPInstance) -> int:
    k = len(instance.gtsp_set_section)
    in_mst = [False] * k
    key = [math.inf] * k
    key[0] = 0
    pq = [(0,0)]
    total = 0
    # compute lower bound using an MST
    while pq:
        w, u = heapq.heappop(pq)
        if in_mst[u]:
            continue
        in_mst[u] = True
        total += w

        for v in range(k):
            if not in_mst[v] and v != u:
                cost = cluster_edge_cost(instance, u, v)
                if cost < math.inf and cost < key[v]:
                    key[v] = cost
                    heapq.heappush(pq, (cost, v))

    return total

import math
from Util.Dataclasses import GTSPInstance  # :contentReference[oaicite:0]{index=0}


def calculateUpperBoundWorstInterClusterSum(instance: GTSPInstance) -> int:
    total = 0
    k = len(instance.gtsp_set_section)

    for ci in range(k):
        worst_for_ci = 0

        for cj in range(k):
            if cj == ci:
                continue

            for u in instance.gtsp_set_section[ci]:
                for v in instance.gtsp_set_section[cj]:
                    if u == v:
                        continue
                    cost = instance.edge_weights[u][v]
                    if cost > 0 and cost > worst_for_ci:
                        worst_for_ci = cost

        if worst_for_ci == 0:
            raise ValueError(f"No valid inter-cluster edge found for cluster {ci}.")

        total += worst_for_ci

    return total
