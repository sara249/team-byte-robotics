import sys
import time
from typing import List

import dimod
from dimod import SimulatedAnnealingSampler
from dwave.samplers import TabuSampler
import numpy as np

from QuantumOptimization.QUBO_TSP import build_tsp_qubo_alternative
from Util.Dataclasses import GTSPInstance, calculateSolutionCost
from Util.Randomizer import Randomizer
from .DirectGTSPQuboSolver import DirectGTSPQuboSolver
from .NoonBeanTSPSolver import NoonBeanTSPSolver
from .SolverInterface import SolverInterface


class ClusterDynProgSolver(SolverInterface):
    """
    QUBO on cluster-level TSP matrix W -> decode cluster order -> DP to choose nodes.

    Returns a GTSP tour (nodes) and true GTSP cost.
    """

    def solve(self, instance, penalty, config):
        # Solve cluster-order via TSP-QUBO
        start_time_0 = time.time()
        Q, weightMatrix = self.build_cluster_tsp_qubo(instance, penalty)
        time_interval_0 = time.time() - start_time_0

        solveJobResult, quantumTime = SolverInterface.sampleWithLunaQuantum(Q)

        time_start_1 = time.time()
        bestCost = sys.maxsize
        bestClusterOrder = None
        for sample in solveJobResult.samples:
            try:
                clusterOrder = self.decode_tour(sample, len(weightMatrix))
                cost = self.calculateClusterCost(clusterOrder, weightMatrix)
                if cost < bestCost:
                    bestCost = cost
                    bestClusterOrder = clusterOrder
            except Exception as e:
                continue

        if bestClusterOrder is None:
            raise ValueError("No valid solution found by quantum solver!")
        gtsp_tour = self.solve_gtsp_dp(bestClusterOrder, instance)
        time_interval_1 = time.time() - time_start_1


        cost = calculateSolutionCost(gtsp_tour, instance)

        classical_time = time_interval_0 + time_interval_1

        return gtsp_tour, cost, classical_time, quantumTime


    @staticmethod
    def calculateClusterCost(clusterOrder, weightMatrix):
        cost = 0

        seen = set()
        for i in range(len(clusterOrder)):
            u = clusterOrder[i]
            v = clusterOrder[(i+1) % len(clusterOrder)]

            # Also: We sanitize in case the solution is invalid => we dont want to sample solutions that have mistakes

            #   zero edge=>
            if weightMatrix[u][v] == 0:
                raise ValueError(f"Zero edge in tour: u: {u}; v:{v}; {clusterOrder};")

            # Cluster visited twice
            if u in seen:
                raise ValueError(f"Cluster visited twice in clusterOrder: {u}; order={clusterOrder}")
            seen.add(u)

            # every node has to be in the tour
            if not i in clusterOrder:
                raise ValueError(f"Cluster {i} is not visited in the tour!")

            cost += weightMatrix[u][v]
        return cost



    @staticmethod
    def decode_tour(solution, num_nodes):
        """
        Decodes your GTSP encoding from build_gtsp_qubo():
          idx(step, node) = step * N + node
        Returns: tour (list of node indices, length K)
        """
        N = num_nodes

        bits = [int(b) for b in solution]  # length N*K

        tour = []
        for step in range(N):
            row = bits[step * N: (step + 1) * N]
            chosen = row.index(1)  # assumes exactly one 1 per step
            tour.append(chosen)

        return tour


    @staticmethod
    def build_cluster_tsp_qubo(instance, penalty):
        """
        Uses your existing TSP-QUBO encoding implicitly via the interface decoder format.
        Since decode_tour assumes variables x_i_j, you must build QUBO using that encoding.

        If you already expose build_tsp_qubo_alternative somewhere and prefer using it directly,
        replace this function by importing it and returning build_tsp_qubo_alternative(W, penalty).

        """
        D = instance.edge_weights
        clusters = instance.gtsp_set_section
        K = instance.gtsp_sets

        weightMatrix = np.zeros((K, K))

        for a in range(K):
            for b in range(K):
                if a == b:
                    weightMatrix[a][b] = 0
                    continue

                best = SolverInterface.INF
                for i in clusters[a]:
                    for j in clusters[b]:
                        if D[i][j] > 0:
                            best = min(best, D[i][j])

                weightMatrix[a][b] = best
        return build_tsp_qubo_alternative(weightMatrix, penalty), weightMatrix

    @staticmethod
    def solve_gtsp_dp(cluster_order, instance):
        D = instance.edge_weights
        clusters = instance.gtsp_set_section
        K = len(cluster_order)

        costDict = {} # tracks the cost of each previous cluster
        parent = {}

        # Starting in the first cluster has 0 cost
        firstClusterIdx = cluster_order[0]
        for v in clusters[firstClusterIdx]:
            costDict[v] = 0

        for step in range(1, K):
            newCostDict = {} # tracks the node costs in the current cluster
            new_parent = {} # this tracks individual nodes
            currentClusterIdx = cluster_order[step]
            for u in costDict:
                for v in clusters[currentClusterIdx]:
                    if D[u][v] == 0:
                        continue
                    cost = costDict[u] + D[u][v]
                    if v not in newCostDict or cost < newCostDict[v]:
                        newCostDict[v] = cost
                        new_parent[v] = u

            if not newCostDict:
                raise ValueError(f"No valid solution could be derived from cluster order: {cluster_order}")

            costDict = newCostDict
            parent[step] = new_parent

        # close the tour
        best_end = None
        best_cost = SolverInterface.INF

        for v in costDict:
            for u in clusters[firstClusterIdx]:
                if D[v][u] == 0:
                    continue
                cost = costDict[v] + D[v][u]
                if cost < best_cost:
                    best_cost = cost
                    best_end = v

        if best_end is None:
            raise ValueError("No valid tour closure")

        # reconstruct
        tour = [best_end]
        for step in reversed(range(1, K)):
            best_end = parent[step][best_end]
            tour.append(best_end)

        tour.reverse()
        return tour