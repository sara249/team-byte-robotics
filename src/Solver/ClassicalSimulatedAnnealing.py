from Optimization.SimulatedAnnealing import simulatedAnnealing_simple
from .SolverInterface import SolverInterface

class ClassicalSimulatedAnnealing(SolverInterface):

    def solve(self, instance, penalty):
        return simulatedAnnealing_simple(instance)