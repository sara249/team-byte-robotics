import time

import dimod
from dimod import SimulatedAnnealingSampler
from dwave.samplers import TabuSampler
import numpy as np

from QuantumOptimization.QUBO_TSP import build_tsp_qubo_alternative
from Util.Randomizer import Randomizer
from .DirectGTSPQuboSolver import DirectGTSPQuboSolver
from .NoonBeanTSPSolver import NoonBeanTSPSolver
from .SolverInterface import SolverInterface


class ClusterDynProgSolver(SolverInterface):
    """
    QUBO on cluster-level TSP matrix W -> decode cluster order -> DP to choose nodes.

    Returns a GTSP tour (nodes) and true GTSP cost.
    """

    def solve(self, instance, penalty, config, wandb_run):
        # Solve cluster-order via TSP-QUBO
        start = time.time()
        Q, weightMatrix = self.build_cluster_tsp_qubo(instance, penalty)
        solution, lunaTime = SolverInterface.sampleWithLunaQuantum(Q)

        # decode cluster order (tour over clusters 0..K-1)
        cluster_order = self.decode_tour(solution, len(weightMatrix))
        # DP picks concrete nodes for that cluster order
        gtsp_tour, gtsp_cost = self.solve_gtsp_dp(cluster_order, instance)
        time_end = time.time()
        return gtsp_tour, gtsp_cost, time_end - start - lunaTime, lunaTime


    @staticmethod
    def decode_tour(solution, num_nodes):
        """
        Decodes your GTSP encoding from build_gtsp_qubo():
          idx(step, node) = step * N + node
        Returns: tour (list of node indices, length K)
        """
        N = num_nodes

        bits = [int(b) for b in solution.samples[solution.best_sample_idx]]  # length N*K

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

        weightMatrix = np.full((K, K), SolverInterface.INF)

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
        best_cost = SolverInterface.INF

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