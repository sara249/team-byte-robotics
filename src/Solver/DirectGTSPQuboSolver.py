import time

from dimod import SimulatedAnnealingSampler
import numpy as np
import dimod
from dwave.samplers import TabuSampler

from QuantumOptimization.GTSPQuboMatrix import build_gtsp_qubo
from Util.Dataclasses import calculateSolutionCost
from Util.Randomizer import Randomizer
from .SolverInterface import SolverInterface

class DirectGTSPQuboSolver(SolverInterface):

    def solve(self, instance, penalty, config, wandb_run):
        Q = build_gtsp_qubo(instance)
        n = Q.shape[0]
        Q_dict = {(i, j): Q[i, j] for i in range(n) for j in range(i, n) if Q[i, j] != 0}

        bqm = dimod.BinaryQuadraticModel.from_qubo(Q_dict)
        sampler = SimulatedAnnealingSampler()
        start = time.time()
        sampleset = sampler.sample(bqm, num_reads=1, num_sweeps=1000, seed = Randomizer.getSeed())
        classical_time = time.time() - start

        best = sampleset.first
        x = np.array([best.sample[i] for i in range(n)])

        tour = self.decodeTour(x, instance)
        cost = calculateSolutionCost(tour, instance)

        quantum_time = 0

        return tour, cost, classical_time, quantum_time

    @staticmethod
    def decodeTour(x, instance):
        N = instance.dimension
        K = instance.gtsp_sets
        tour = []
        for k in range(K):
            row = x[k * N:(k + 1) * N]
            tour.append(int(np.argmax(row)))
        return tour
