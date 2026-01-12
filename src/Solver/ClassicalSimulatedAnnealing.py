import time

from Optimization.SimulatedAnnealing import simulatedAnnealing_simple, simulatedAnnealing
from .SolverInterface import SolverInterface

class ClassicalSimulatedAnnealing(SolverInterface):

    def solve(self, instance, penalty, config, wandb_run):
        start = time.time()
        tour, cost = simulatedAnnealing_simple(instance, config, wandb_run)
        classical_time = time.time() - start
        quantum_time = 0
        return tour, cost, classical_time, quantum_time
