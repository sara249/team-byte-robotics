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
    def solve(self, instance, penalty, config, wandb_run):
        distance_matrix = NoonBeanTSPSolver.build_noonbean_weightmatrix(instance)
        QUBO = build_tsp_qubo_alternative(distance_matrix, penalty)

        bqm = dimod.BinaryQuadraticModel.from_qubo(QUBO)
        sampler = TabuSampler()
        start = time.time()
        sampleset = sampler.sample(bqm, num_reads=SolverInterface.reads,  seed = Randomizer.getSeed())
        classical_time = time.time() - start
        quantum_time = 0
        best = sampleset.first

        tsp_tour, _ = self.decode_tour(best.sample, distance_matrix)
        gtsp_tour = self.project_to_gtsp(tsp_tour, instance)
        cost = calculateSolutionCost(gtsp_tour, instance)

        return gtsp_tour, cost, classical_time, quantum_time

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

