from src.Optimization.LocalSearch import stochasticLocalSearch
from src.Optimization.SimulatedAnnealing import simulatedAnnealing
from src.Optimization.RandomSearch import randomSearch, OneShotRandom
#from Optimization.GLNS import gLargeNeighborhoodSearch  # optional

ALGO_MAP = {
    "Stochastic Local Search": stochasticLocalSearch,
    "Simulated Annealing": simulatedAnnealing,
    "Random Search": randomSearch,
    "Random Sampling": OneShotRandom,
    #"GLNS": gLargeNeighborhoodSearch
}
