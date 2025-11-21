import heapq

from Util.Dataclasses import GTSPInstance


def calculateLowerBoundSolutionCost(instance: GTSPInstance) -> int:
    interClusterEdges =[]
    for cluster in instance.gtsp_set_section:
        for node in cluster:
            for value in instance.edge_weights[node-1]:
                if value > 0:
                    interClusterEdges.append(value)

    return sum(list(heapq.nsmallest(instance.gtsp_sets - 1, interClusterEdges)))