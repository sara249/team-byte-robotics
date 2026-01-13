import time

from Optimization.LocalSearch import stochasticLocalSearch
from Optimization.SimulatedAnnealing import simulatedAnnealing_simple, simulatedAnnealing
from .SolverInterface import SolverInterface

class ClassicalLocalSearch(SolverInterface):

    def solve(self, instance, penalty, config, wandb_run):
        start = time.time()
        cost, tour = stochasticLocalSearch(instance, config, wandb_run)
        classical_time = time.time() - start
        quantum_time = 0
        return tour, cost, classical_time, quantum_time
