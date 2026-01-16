import time

import dimod
from dimod import SimulatedAnnealingSampler
from dwave.samplers import TabuSampler
import numpy as np

from QuantumOptimization.Noon_Bean import transform_instance
from QuantumOptimization.QUBO_TSP import build_tsp_qubo, build_tsp_qubo_alternative
from Util.Dataclasses import calculateSolutionCost
from Util.Randomizer import Randomizer
from .SolverInterface import SolverInterface


class NoonBeanTSPSolver(SolverInterface):
    def solve(self, instance, penalty, config):
        distance_matrix = transform_instance(instance)
        QUBO = build_tsp_qubo(distance_matrix, penalty)

        time_start = time.time()
        distance_matrix = NoonBeanTSPSolver.build_noonbean_weightmatrix(instance)
        QUBO = build_tsp_qubo_alternative(distance_matrix, penalty)

        solution, lunaTime = SolverInterface.sampleWithLunaQuantum(QUBO)

        tsp_tour = self.decode_tour(solution, instance)
        gtsp_tour = self.project_to_gtsp(tsp_tour, instance)
        time_end = time.time()
        cost = calculateSolutionCost(gtsp_tour, instance)

        return gtsp_tour, cost, time_end - time_start - lunaTime, lunaTime

    @staticmethod
    def decode_tour(solution, instance):
        """
        Decodes your GTSP encoding from build_gtsp_qubo():
          idx(step, node) = step * N + node
        Returns: tour (list of node indices, length K)
        """
        N = instance.dimension

        bits = [int(b) for b in solution.samples[solution.best_sample_idx]]  # length N*K

        tour = []
        for step in range(N):
            row = bits[step * N: (step + 1) * N]
            chosen = row.index(1)  # assumes exactly one 1 per step
            tour.append(chosen)

        return tour

    @staticmethod
    def project_to_gtsp(tour, instance):
        cluster_of = {}
        for cid, cluster in enumerate(instance.gtsp_set_section):
            for v in cluster:
                cluster_of[v] = cid

        seen = set()
        gtsp_tour = []

        for v in tour:
            cid = cluster_of.get(v)
            if cid is not None and cid not in seen:
                seen.add(cid)
                gtsp_tour.append(v)

        return gtsp_tour

    @staticmethod
    def build_noonbean_weightmatrix(instance):
        """
        Transforms a GTSP instance into a noonbean weight matrix (relaxing cluster edges etc.)
        Computes the
        :param instance:
        :return:
        """
        transformed_cost_matrix = transform_instance(instance)
        number_of_nodes = instance.dimension

        # Start with everything forbidden
        weight_matrix = np.full(
            (number_of_nodes, number_of_nodes),
            SolverInterface.INF,
            dtype=float,
        )

        for u in range(number_of_nodes):
            for v in range(number_of_nodes):

                edge_cost = transformed_cost_matrix[u][v]
                if 0 < edge_cost < SolverInterface.INF: # TODO: Check why zero edges need to be "punished" here. QUBO formulation should prevent this but doesnt!
                    weight_matrix[u, v] = edge_cost
                else :
                    weight_matrix[u, v] = SolverInterface.INF

        return weight_matrix

