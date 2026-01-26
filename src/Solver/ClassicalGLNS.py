import time

from Optimization.GLNS import gLargeNeighborhoodSearch_simple
from Optimization.LocalSearch import stochasticLocalSearch, stochasticLocalSearch_simple
from Optimization.SimulatedAnnealing import simulatedAnnealing_simple, simulatedAnnealing
from Util.Dataclasses import calculateSolutionCost
from .SolverInterface import SolverInterface

class ClassicalGLNS(SolverInterface):

    def solve(self, instance, penalty, config):
        start = time.time()
        cost, tour = gLargeNeighborhoodSearch_simple(instance)
        cost = calculateSolutionCost(tour, instance)
        classical_time = time.time() - start
        quantum_time = 0
        return tour, cost, classical_time, quantum_time
