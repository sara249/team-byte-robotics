import copy

from src.Optimization.LocalSearch import stochasticLocalSearch
from src.Util.Dataclasses import GTSPInstance


def optimize(instance: GTSPInstance) -> GTSPInstance:

    new_instance = copy.deepcopy(instance)

    # 1000 is a stub for a random magic number
    cost, solution = stochasticLocalSearch(new_instance)

    return new_instance
