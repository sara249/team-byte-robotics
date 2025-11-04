import copy

from src.Util.Dataclasses import GTSPInstance


def optimize(instance: GTSPInstance) -> GTSPInstance:

    new_instance = copy.deepcopy(instance)

    # 1000 is a stub for a random magic number
    for i in range(1000):
        # TODO: optimization code goes here
        continue

    return new_instance
