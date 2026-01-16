import time

from dimod import SimulatedAnnealingSampler
from luna_quantum import LunaSolve
import numpy as np
import dimod
from dwave.samplers import TabuSampler

from QuantumOptimization.GTSPQuboMatrix import build_gtsp_qubo
from Util.Dataclasses import calculateSolutionCost
from Util.Randomizer import Randomizer
from .SolverInterface import SolverInterface
from luna_quantum.algorithms import QBSolvLikeQpu
from luna_quantum.algorithms import QuantumAnnealing
class DirectGTSPQuboSolver(SolverInterface):

    def solve(self, instance, penalty, config, wandb_run):

        time_start = time.time()
        Q = build_gtsp_qubo(instance)
        solution, lunaTime = SolverInterface.sampleWithLunaQuantum(Q)


        tour = self.decode_tour(solution, instance)
        time_end = time.time()

        cost = calculateSolutionCost(tour, instance)

        quantum_time = lunaTime

        return tour, cost, time_end - time_start - quantum_time, quantum_time

    @staticmethod
    def decode_tour(solution, instance):
        """
        Decodes your GTSP encoding from build_gtsp_qubo():
          idx(step, node) = step * N + node
        Returns: tour (list of node indices, length K)
        """
        N = instance.dimension
        K = instance.gtsp_sets

        bits = [int(b) for b in solution.samples[solution.best_sample_idx]]  # length N*K

        tour = []
        for step in range(K):
            row = bits[step * N: (step + 1) * N]
            chosen = row.index(1)  # assumes exactly one 1 per step
            tour.append(chosen)

        return tour
