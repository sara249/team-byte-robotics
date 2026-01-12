import time

import dimod
from dimod import SimulatedAnnealingSampler
from dwave.samplers import TabuSampler

from QuantumOptimization.Noon_Bean import transform_instance
from QuantumOptimization.QUBO_TSP import build_tsp_qubo
from Util.Dataclasses import calculateSolutionCost
from Util.Randomizer import Randomizer
from .SolverInterface import SolverInterface


class NoonBeanTSPSolver(SolverInterface):
    def solve(self, instance, penalty, config, wandb_run):
        distance_matrix = transform_instance(instance)
        QUBO = build_tsp_qubo(distance_matrix, penalty)

        bqm = dimod.BinaryQuadraticModel.from_qubo(QUBO)
        sampler = SimulatedAnnealingSampler()
        start = time.time()
        sampleset = sampler.sample(bqm, num_reads=1, num_sweeps=1000, seed = Randomizer.getSeed())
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
