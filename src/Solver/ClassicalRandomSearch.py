import time

from Solver.SolverInterface import SolverInterface
from Optimization.RandomSearch import multiShotRandom

class ClassicalRandomSearch(SolverInterface):

    def solve(self, instance, penalty, config):
        num_shots = config.get("qaoa", {}).get("shots") or config.get("qubo", {}).get("num_reads")
        start = time.time()
        best_cost, best_tour, avg_cost = multiShotRandom(instance, num_shots)
        classical_time = time.time() - start
        return best_tour, best_cost, classical_time, 0, avg_cost
