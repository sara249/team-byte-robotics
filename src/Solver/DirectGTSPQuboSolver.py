import sys
import time

from dimod import SimulatedAnnealingSampler
from luna_quantum import LunaSolve
import numpy as np
import dimod
from dwave.samplers import TabuSampler

from QuantumOptimization.GTSPQuboMatrix import build_gtsp_qubo
from Util.Dataclasses import calculateSolutionCost, validateSolution
from Util.Randomizer import Randomizer
from .SolverInterface import SolverInterface
from luna_quantum.algorithms import QBSolvLikeQpu
from luna_quantum.algorithms import QuantumAnnealing
class DirectGTSPQuboSolver(SolverInterface):

    def solve(self, instance, penalty, config):
        time_start = time.time()
        Q = build_gtsp_qubo(instance)
        time_interval = time.time() - time_start

        solveJobResult, quantumTime = SolverInterface.sampleWithLunaQuantum(Q)

        time_start_2 = time.time()
        bestCost = sys.maxsize
        bestSolution = None
        for sample in solveJobResult.samples:
            try:
                tour = self.decode_tour(sample, instance)
                cost = calculateSolutionCost(tour, instance)
                validateSolution(tour, instance)
                if cost < bestCost:
                    bestCost = cost
                    bestSolution = tour
            except Exception as e:
                continue


        if bestSolution is None:
            raise ValueError("No valid solution found by quantum solver!")
        time_interval_2 = time.time() - time_start_2

        classicalTime = time_interval + time_interval_2
        return bestSolution, bestCost, classicalTime, quantumTime


    @staticmethod
    def decode_tour(solution, instance):
        """
        Decodes your GTSP encoding from build_gtsp_qubo():
          idx(step, node) = step * N + node
        Returns: tour (list of node indices, length K)
        """
        N = instance.dimension
        K = instance.gtsp_sets

        bits = [int(b) for b in solution]  # length N*K

        tour = []
        for step in range(K):
            row = bits[step * N: (step + 1) * N]
            chosen = row.index(1)  # assumes exactly one 1 per step
            tour.append(chosen)

        return tour
