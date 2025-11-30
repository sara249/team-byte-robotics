import heapq
import math 

from Util.Dataclasses import GTSPInstance


def cluster_edge_cost(instance, ci, cj):
    best = math.inf
    for u in instance.gtsp_set_section[ci]:
        for v in instance.gtsp_set_section[cj]:
            cost = instance.edge_weights[u][v]
            if cost > 0 and cost < best:   # <---Ignore edges with 0
                best = cost
    return best

def calculateLowerBoundSolutionCost(instance: GTSPInstance) -> int:
    k = len(instance.gtsp_set_section)
    
    in_mst = [False] * k
    key = [math.inf] * k
    key[0] = 0  # start arbitrary
    pq = [(0,0)]
    total = 0

    while pq:
        w, u = heapq.heappop(pq)
        if in_mst[u]:
            continue
        in_mst[u] = True
        total += w

        for v in range(k):
            if not in_mst[v] and v != u:
                cost = cluster_edge_cost(instance, u, v)
                if cost < math.inf and cost < key[v]:   # <-- only valid edges
                    key[v] = cost
                    heapq.heappush(pq, (cost, v))

    return total
# def calculateLowerBoundSolutionCost(instance: GTSPInstance) -> int:
#     interClusterEdges =[]
#     for cluster in instance.gtsp_set_section:
#         for node in cluster:
#             for value in instance.edge_weights[node]:
#                 if value > 0:
#                     interClusterEdges.append(value)

#     return sum(list(heapq.nsmallest(instance.gtsp_sets, interClusterEdges)))