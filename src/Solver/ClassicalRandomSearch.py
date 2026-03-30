import time

from src.Optimization.RandomSearch import OneShotRandom
from .SolverInterface import SolverInterface

class ClassicalRandomSearch(SolverInterface):

    def solve(self, instance, penalty, config):
        start = time.time()
        cost, tour = OneShotRandom(instance)
        classical_time = time.time() - start
        quantum_time = 0
        return tour, cost, classical_time, quantum_time
    