from Optimization.LocalSearch import stochasticLocalSearch
from Optimization.SimulatedAnnealing import simulatedAnnealing
from Optimization.RandomSearch import randomSearch, OneShotRandom
# from Optimization.GLNS import gLargeNeighborhoodSearch  # optional

ALGO_MAP = {
    "Stochastic Local Search": stochasticLocalSearch,
    "Simulated Annealing": simulatedAnnealing,
    "Random Search": randomSearch,
    "Random Sampling": OneShotRandom
}
